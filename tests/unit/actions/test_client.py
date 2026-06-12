from __future__ import annotations

import inspect
from unittest import mock

import pytest

from hcloud import Client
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

    def test_wait_until_finished_timeout_expires(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
    ):
        """Timeout should raise ActionTimeoutException when the action is still
        running after the deadline, even if max_retries is large."""
        # The action stays running forever.
        request_mock.return_value = {"action": action1_running}

        clock = [0.0]
        sleep_log = []

        def fake_monotonic():
            return clock[0]

        def fake_sleep(seconds):
            sleep_log.append(seconds)
            # Simulate that sleeping advances the monotonic clock.
            clock[0] += seconds

        with (
            mock.patch("hcloud.actions.client.time.monotonic", side_effect=fake_monotonic),
            mock.patch("hcloud.actions.client.time.sleep", side_effect=fake_sleep),
        ):
            with pytest.raises(ActionTimeoutException):
                bound_running_action.wait_until_finished(
                    max_retries=100,
                    timeout=5.0,
                )

        # Every sleep should have been clamped to the remaining budget.
        for s in sleep_log:
            assert s <= 5.0 + 1e-9
        # Total slept time must not exceed the deadline (with tolerance).
        assert sum(sleep_log) <= 5.0 + 1e-9

    def test_wait_until_finished_timeout_clamps_exponential_backoff(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
    ):
        """With a slow/exponential interval function, sleep must be clamped to
        the remaining wall-clock budget and not overshoot the deadline."""
        request_mock.return_value = {"action": action1_running}

        clock = [0.0]
        sleep_log = []

        def fake_monotonic():
            return clock[0]

        def fake_sleep(seconds):
            sleep_log.append(seconds)
            clock[0] += seconds

        # Exponential backoff: 1, 2, 4, 8, ... seconds.
        def backoff(retries):
            return 2 ** (retries - 1)

        bound_running_action._client._client._poll_interval_func = backoff

        with (
            mock.patch("hcloud.actions.client.time.monotonic", side_effect=fake_monotonic),
            mock.patch("hcloud.actions.client.time.sleep", side_effect=fake_sleep),
        ):
            with pytest.raises(ActionTimeoutException):
                bound_running_action.wait_until_finished(
                    max_retries=100,
                    timeout=6.0,
                )

        # The backoff would ask for 1 + 2 + 4 = 7s > 6s budget, so the last
        # sleeps must be clamped and total must not exceed 6s.
        assert sum(sleep_log) <= 6.0 + 1e-9
        # At least one sleep should have been clamped (i.e. shorter than the
        # raw backoff value).
        raw_intervals = [backoff(i) for i in range(1, len(sleep_log) + 1)]
        assert any(actual < raw for actual, raw in zip(sleep_log, raw_intervals))

    def test_wait_until_finished_terminal_result_at_deadline_boundary(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
        action1_success,
    ):
        """When the deadline expires but the final reload shows success, the
        real terminal result must be preferred over a timeout."""
        # First reload: running. After sleep, deadline expires, final reload: success.
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_success},
        ]

        clock = [0.0]

        def fake_monotonic():
            return clock[0]

        def fake_sleep(seconds):
            # Advance past the deadline during sleep.
            clock[0] += seconds + 10.0

        with (
            mock.patch("hcloud.actions.client.time.monotonic", side_effect=fake_monotonic),
            mock.patch("hcloud.actions.client.time.sleep", side_effect=fake_sleep),
        ):
            # Should NOT raise -- action completed successfully at the boundary.
            bound_running_action.wait_until_finished(
                max_retries=100,
                timeout=1.0,
            )

        assert bound_running_action.status == "success"

    def test_wait_until_finished_error_at_deadline_boundary(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
        action1_error,
    ):
        """An action that ends in the error state at the deadline boundary must
        raise ActionFailedException, not ActionTimeoutException."""
        request_mock.side_effect = [
            {"action": action1_running},
            {"action": action1_error},
        ]

        clock = [0.0]

        def fake_monotonic():
            return clock[0]

        def fake_sleep(seconds):
            clock[0] += seconds + 10.0

        with (
            mock.patch("hcloud.actions.client.time.monotonic", side_effect=fake_monotonic),
            mock.patch("hcloud.actions.client.time.sleep", side_effect=fake_sleep),
        ):
            with pytest.raises(ActionFailedException) as exc:
                bound_running_action.wait_until_finished(
                    max_retries=100,
                    timeout=1.0,
                )

        assert exc.value.action.id == 1
        assert bound_running_action.status == "error"

    def test_wait_until_finished_max_retries_still_wins_without_timeout(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
    ):
        """Without a timeout, max_retries must still govern the polling limit,
        preserving backward compatibility."""
        request_mock.return_value = {"action": action1_running}

        with pytest.raises(ActionTimeoutException):
            bound_running_action.wait_until_finished(max_retries=2)

        # Initial reload + 1 retry poll (max_retries=2 means 1 retry allowed
        # after initial check, matching the pre-change semantics where
        # retries < max_retries gates the sleep).
        # With the new code: retries starts at 0, incremented to 1 after first
        # running check; 1 < 2 so sleep; then reloaded; incremented to 2;
        # 2 >= 2 so raise. So request_mock called 2 times.
        assert request_mock.call_count == 2

    def test_wait_until_finished_timeout_zero_raises_immediately(
        self,
        request_mock: mock.MagicMock,
        bound_running_action,
        action1_running,
    ):
        """A zero-second timeout should expire after the first reload shows
        running, without sleeping."""
        request_mock.return_value = {"action": action1_running}

        clock = [0.0]
        sleep_calls = []

        def fake_monotonic():
            return clock[0]

        def fake_sleep(seconds):
            sleep_calls.append(seconds)
            clock[0] += seconds

        with (
            mock.patch("hcloud.actions.client.time.monotonic", side_effect=fake_monotonic),
            mock.patch("hcloud.actions.client.time.sleep", side_effect=fake_sleep),
        ):
            with pytest.raises(ActionTimeoutException):
                bound_running_action.wait_until_finished(
                    max_retries=100,
                    timeout=0.0,
                )

        # No sleep should have occurred -- deadline was already at 0.
        assert len(sleep_calls) == 0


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
