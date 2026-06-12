from __future__ import annotations

import inspect
from unittest import mock

import pytest

from hcloud import Client, exponential_backoff_function
from hcloud.actions import (
    ActionFailedException,
    ActionsClient,
    ActionTimeoutException,
    BoundAction,
    ResourceActionsClient,
)
from hcloud.certificates import BoundCertificate, CertificatesClient
from hcloud.core import BoundModelBase, ResourceClientBase
from hcloud.firewalls import BoundFirewall, FirewallsClient
from hcloud.floating_ips import BoundFloatingIP, FloatingIPsClient
from hcloud.images import BoundImage, ImagesClient
from hcloud.load_balancers import BoundLoadBalancer, LoadBalancersClient
from hcloud.networks import BoundNetwork, NetworksClient
from hcloud.primary_ips import BoundPrimaryIP, PrimaryIPsClient
from hcloud.servers import BoundServer, ServersClient
from hcloud.storage_boxes import BoundStorageBox, StorageBoxesClient
from hcloud.volumes import BoundVolume, VolumesClient
from hcloud.zones import BoundZone, ZonesClient

from ..conftest import assert_bound_action1, assert_bound_action2

resources_with_actions: dict[str, tuple[ResourceClientBase, BoundModelBase]] = {
    "certificates": (CertificatesClient, BoundCertificate),
    "firewalls": (FirewallsClient, BoundFirewall),
    "floating_ips": (FloatingIPsClient, BoundFloatingIP),
    "images": (ImagesClient, BoundImage),
    "load_balancers": (LoadBalancersClient, BoundLoadBalancer),
    "networks": (NetworksClient, BoundNetwork),
    "primary_ips": (PrimaryIPsClient, BoundPrimaryIP),
    "servers": (ServersClient, BoundServer),
    "volumes": (VolumesClient, BoundVolume),
    "zones": (ZonesClient, BoundZone),
    "storage_boxes": (StorageBoxesClient, BoundStorageBox),
}


def test_resources_with_actions(client: Client):
    """
    Ensure that the list of resource clients above is up to date.
    """
    members = inspect.getmembers(
        client,
        predicate=lambda p: isinstance(p, ResourceClientBase) and hasattr(p, "actions"),
    )
    for name, member in members:
        assert name in resources_with_actions

        resource_client_class, _ = resources_with_actions[name]
        assert member.__class__ is resource_client_class

    assert len(members) == len(resources_with_actions)


class FakeClock:
    """Controllable monotonic clock for deterministic action-polling tests.

    ``monotonic()`` returns the current virtual time and ``sleep()`` advances
    it, allowing wall-clock deadlines to be exercised without real waiting.
    """

    def __init__(self, start: float = 0.0):
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.now += duration


class TestBoundAction:
    @pytest.fixture()
    def bound_running_action(self, client: Client, action1_running):
        return BoundAction(client=client.actions, data=action1_running)

    def test_wait_until_finished(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
        action1_success,
    ):
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_success},
        ]

        bound_running_action.wait_until_finished()

        request_mock.assert_called_with(
            method="GET",
            url="/actions/1",
        )

        assert bound_running_action.status == "success"
        assert bound_running_action.id == 1

        assert request_mock.call_count == 2

    def test_wait_until_finished_with_error(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
        action1_error,
    ):
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_error},
        ]

        with pytest.raises(ActionFailedException) as exc:
            bound_running_action.wait_until_finished()

        assert bound_running_action.status == "error"
        assert bound_running_action.id == 1
        assert exc.value.action.id == 1

        assert request_mock.call_count == 2

    def test_wait_until_finished_max_retries(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
        action1_success,
    ):
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_running},
            {"action": action1_success},
        ]

        with pytest.raises(ActionTimeoutException) as exc:
            bound_running_action.wait_until_finished(max_retries=1)

        assert bound_running_action.status == "running"
        assert bound_running_action.id == 1
        assert exc.value.action.id == 1

        assert request_mock.call_count == 1

    @staticmethod
    def _bound_action(
        request_mock: mock.MagicMock,
        data: dict,
        *,
        poll_interval,
        poll_max_retries: int = 120,
    ) -> BoundAction:
        client = Client(
            token="TOKEN",
            poll_interval=poll_interval,
            poll_max_retries=poll_max_retries,
        )
        client._client.request = request_mock
        return BoundAction(client=client.actions, data=data)

    @staticmethod
    def _patched_clock(clock: FakeClock):
        # Replace the ``time`` module used by the action polling loop with our
        # controllable clock so that ``monotonic`` and ``sleep`` stay consistent.
        fake_time = mock.Mock(monotonic=clock.monotonic, sleep=clock.sleep)
        return mock.patch("hcloud.actions.client.time", fake_time)

    def test_wait_until_finished_timeout_clamps_slow_interval(
        self,
        request_mock: mock.MagicMock,
        action1_running,
    ):
        # Exponential backoff would sleep 2, 4, 8, ... seconds between polls.
        bound_action = self._bound_action(
            request_mock,
            action1_running,
            poll_interval=exponential_backoff_function(
                base=1.0, multiplier=2, cap=600.0
            ),
            poll_max_retries=100,
        )
        # The action never finishes.
        request_mock.return_value = {"action": action1_running}

        clock = FakeClock()
        with self._patched_clock(clock):
            with pytest.raises(ActionTimeoutException) as exc:
                bound_action.wait_until_finished(timeout=10.0)

        assert exc.value.action.id == 1
        # Polling never slept past the wall-clock deadline.
        assert clock.now == 10.0
        assert sum(clock.sleeps) == 10.0
        # The last sleep was clamped to the remaining 4s instead of the full
        # exponential interval of 8s.
        assert clock.sleeps == [2.0, 4.0, 4.0]
        # Three polls plus one final reload at the deadline boundary.
        assert request_mock.call_count == 4

    def test_wait_until_finished_timeout_prefers_terminal_result(
        self,
        request_mock: mock.MagicMock,
        action1_running,
        action1_success,
    ):
        bound_action = self._bound_action(
            request_mock,
            action1_running,
            poll_interval=exponential_backoff_function(
                base=1.0, multiplier=2, cap=600.0
            ),
            poll_max_retries=100,
        )
        # The action becomes successful exactly on the boundary reload.
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_running},
            {"action": action1_running},
            {"action": action1_success},
        ]

        clock = FakeClock()
        with self._patched_clock(clock):
            bound_action.wait_until_finished(timeout=10.0)

        # The real terminal result is preferred over a timeout at the boundary.
        assert bound_action.status == "success"
        assert clock.now == 10.0
        assert request_mock.call_count == 4

    def test_wait_until_finished_timeout_error_not_masked(
        self,
        request_mock: mock.MagicMock,
        action1_running,
        action1_error,
    ):
        bound_action = self._bound_action(
            request_mock,
            action1_running,
            poll_interval=exponential_backoff_function(
                base=1.0, multiplier=2, cap=600.0
            ),
            poll_max_retries=100,
        )
        # The action fails exactly on the boundary reload.
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_running},
            {"action": action1_running},
            {"action": action1_error},
        ]

        clock = FakeClock()
        with self._patched_clock(clock):
            # A failed action must raise ActionFailedException, never be masked
            # as an ActionTimeoutException at the deadline boundary.
            with pytest.raises(ActionFailedException) as exc:
                bound_action.wait_until_finished(timeout=10.0)

        assert bound_action.status == "error"
        assert exc.value.action.id == 1
        assert request_mock.call_count == 4

    def test_wait_until_finished_timeout_with_max_retries(
        self,
        request_mock: mock.MagicMock,
        action1_running,
    ):
        # A constant 1s interval with a generous 1000s timeout: max_retries is
        # reached long before the wall-clock deadline.
        bound_action = self._bound_action(
            request_mock,
            action1_running,
            poll_interval=1.0,
            poll_max_retries=120,
        )
        request_mock.return_value = {"action": action1_running}

        clock = FakeClock()
        with self._patched_clock(clock):
            with pytest.raises(ActionTimeoutException) as exc:
                bound_action.wait_until_finished(max_retries=2, timeout=1000.0)

        assert exc.value.action.id == 1
        # Stopped by max_retries, well before the timeout deadline.
        assert clock.now == 1.0
        assert clock.sleeps == [1.0]
        # Two polls (max_retries=2); no extra boundary reload.
        assert request_mock.call_count == 2


class TestResourceActionsClient:
    """
    /<resource>/actions
    /<resource>/actions/<id>
    """

    @pytest.fixture(params=resources_with_actions.keys())
    def resource(self, request) -> str:
        return request.param

    @pytest.fixture()
    def resource_client(self, client: Client, resource: str) -> ResourceActionsClient:
        """
        Extract the resource actions client from the client.
        """
        return getattr(client, resource).actions

    def test_get_by_id(
        self,
        request_mock: mock.MagicMock,
        resource_client: ResourceActionsClient,
        resource: str,
        action_response,
    ):
        request_mock.return_value = action_response

        action = resource_client.get_by_id(1)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/actions/1",
        )

        assert_bound_action1(action, resource_client._parent.actions)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"], "page": 2, "per_page": 10},
        ],
    )
    def test_get_list(
        self,
        request_mock: mock.MagicMock,
        resource_client: ResourceActionsClient,
        resource: str,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        result = resource_client.get_list(**params)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/actions",
            params=params,
        )

        assert result.meta is not None

        actions = result.actions
        assert len(actions) == 2
        assert_bound_action1(actions[0], resource_client._parent.actions)
        assert_bound_action2(actions[1], resource_client._parent.actions)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"]},
        ],
    )
    def test_get_all(
        self,
        request_mock: mock.MagicMock,
        resource_client: ResourceActionsClient,
        resource: str,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        actions = resource_client.get_all(**params)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/actions",
            params={**params, "page": 1, "per_page": 50},
        )

        assert len(actions) == 2
        assert_bound_action1(actions[0], resource_client._parent.actions)
        assert_bound_action2(actions[1], resource_client._parent.actions)


class TestResourceObjectActionsClient:
    """
    /<resource>/<id>/actions
    """

    @pytest.fixture(params=resources_with_actions.keys())
    def resource(self, request):
        return request.param

    @pytest.fixture()
    def resource_client(self, client: Client, resource: str) -> ResourceClientBase:
        return getattr(client, resource)

    @pytest.fixture()
    def bound_model(self, client: Client, resource: str) -> BoundModelBase:
        _, bound_model_class = resources_with_actions[resource]
        resource_client = getattr(client, resource)
        return bound_model_class(resource_client, data={"id": 1})

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"], "page": 2, "per_page": 10},
        ],
    )
    def test_get_actions_list(
        self,
        request_mock: mock.MagicMock,
        resource_client: ResourceClientBase,
        resource: str,
        bound_model: BoundModelBase,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        result = resource_client.get_actions_list(bound_model, **params)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/1/actions",
            params=params,
        )

        assert result.meta is not None

        actions = result.actions
        assert len(actions) == 2
        assert_bound_action1(actions[0], resource_client._parent.actions)
        assert_bound_action2(actions[1], resource_client._parent.actions)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"]},
        ],
    )
    def test_get_actions(
        self,
        request_mock: mock.MagicMock,
        resource_client: ResourceClientBase,
        resource: str,
        bound_model: BoundModelBase,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        actions = resource_client.get_actions(bound_model, **params)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/1/actions",
            params={**params, "page": 1, "per_page": 50},
        )

        assert len(actions) == 2
        assert_bound_action1(actions[0], resource_client._parent.actions)
        assert_bound_action2(actions[1], resource_client._parent.actions)


class TestBoundModelActions:
    """
    /<resource>/<id>/actions
    """

    @pytest.fixture(params=resources_with_actions.keys())
    def resource(self, request):
        return request.param

    @pytest.fixture()
    def bound_model(self, client: Client, resource: str) -> ResourceClientBase:
        _, bound_model_class = resources_with_actions[resource]
        resource_client = getattr(client, resource)
        return bound_model_class(resource_client, data={"id": 1})

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"], "page": 2, "per_page": 10},
        ],
    )
    def test_get_actions_list(
        self,
        request_mock: mock.MagicMock,
        bound_model: BoundModelBase,
        resource: str,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        result = bound_model.get_actions_list(**params)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/1/actions",
            params=params,
        )

        assert result.meta is not None

        actions = result.actions
        assert len(actions) == 2
        assert_bound_action1(actions[0], bound_model._client._parent.actions)
        assert_bound_action2(actions[1], bound_model._client._parent.actions)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"]},
        ],
    )
    def test_get_actions(
        self,
        request_mock: mock.MagicMock,
        bound_model: BoundModelBase,
        resource: str,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        actions = bound_model.get_actions(**params)

        request_mock.assert_called_with(
            method="GET",
            url=f"/{resource}/1/actions",
            params={**params, "page": 1, "per_page": 50},
        )

        assert len(actions) == 2
        assert_bound_action1(actions[0], bound_model._client._parent.actions)
        assert_bound_action2(actions[1], bound_model._client._parent.actions)


class TestActionsClient:
    @pytest.fixture()
    def actions_client(self, client: Client) -> ActionsClient:
        return client.actions

    def test_get_by_id(
        self,
        request_mock: mock.MagicMock,
        actions_client: ActionsClient,
        action_response,
    ):
        request_mock.return_value = action_response

        action = actions_client.get_by_id(1)

        request_mock.assert_called_with(
            method="GET",
            url="/actions/1",
        )
        assert_bound_action1(action, actions_client)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"], "page": 2, "per_page": 10},
        ],
    )
    def test_get_list(
        self,
        request_mock: mock.MagicMock,
        actions_client: ActionsClient,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        with pytest.deprecated_call():
            result = actions_client.get_list(**params)

        request_mock.assert_called_with(
            method="GET",
            url="/actions",
            params=params,
        )

        assert result.meta is not None

        actions = result.actions
        assert len(actions) == 2
        assert_bound_action1(actions[0], actions_client)
        assert_bound_action2(actions[1], actions_client)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"status": ["running"], "sort": ["status"]},
        ],
    )
    def test_get_all(
        self,
        request_mock: mock.MagicMock,
        actions_client: ActionsClient,
        action_list_response,
        params,
    ):
        request_mock.return_value = action_list_response

        with pytest.deprecated_call():
            actions = actions_client.get_all(**params)

        request_mock.assert_called_with(
            method="GET",
            url="/actions",
            params={**params, "page": 1, "per_page": 50},
        )

        assert len(actions) == 2
        assert_bound_action1(actions[0], actions_client)
        assert_bound_action2(actions[1], actions_client)
