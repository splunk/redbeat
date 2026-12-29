import json
from datetime import timedelta
from functools import partial
from unittest.mock import patch

import pytest
from celery.schedules import schedule
from redis import Redis
from redis.exceptions import NoPermissionError, ResponseError, WatchError

from redbeat.decoder import to_timestamp
from redbeat.schedulers import RedBeatScheduler, RedBeatSchedulerEntry
from tests.test_jitter_concurrent_updates import app as request_app
from tests.test_jitter_concurrent_updates import create_entry, load
from tests.test_jitter_integration import NOW
from tests.test_jitter_integration import app as redis_app  # noqa: F401

app = request_app


def test_delayed_request_uses_existing_anchor_and_guards_lookahead(app):
    entry = create_entry(app, NOW, kwargs={'value': 'old'})
    next(entry)
    entry = load(entry)
    due = NOW + timedelta(seconds=80)
    entry.kwargs = {'value': 'new'}
    entry.request_run(due)
    stored = load(entry)
    assert stored.kwargs == {'value': 'new'}
    assert stored.last_run_at == due - timedelta(seconds=60)
    assert stored.total_run_count == 1
    assert app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key) == due.timestamp()
    assert stored._strtobool(stored.run_immediately)
    assert not app.redbeat_redis.sismember('run_immediately', entry.key)
    scheduler = RedBeatScheduler(app, lazy=True, max_interval=3600)
    try:
        with patch.object(app, 'send_task') as publish:
            for seconds in (0, 60, 79.999999):
                app.now = lambda: NOW + timedelta(seconds=seconds)
                scheduler.tick()
                publish.assert_not_called()
            app.now = lambda: due
            scheduler.tick()
            publish.assert_called_once()
        finished = load(entry)
        assert finished.last_run_at == due
        assert finished.total_run_count == 2
        assert not finished._strtobool(finished.run_immediately)
        assert (
            app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key)
            == (due + timedelta(seconds=60)).timestamp()
        )
    finally:
        scheduler.close()


@pytest.mark.parametrize('order', [(False, True), (True, False)])
def test_immediate_request_wins_in_either_arrival_order(app, order):
    entry = create_entry(app, first_run_kwargs={'bootstrap': 'first'})
    for index, run_immediately in enumerate(order):
        current = load(entry)
        current.kwargs = {'revision': index}
        due = NOW + timedelta(seconds=0 if run_immediately else 20)
        current.request_run(due, run_immediately=run_immediately)
    stored = load(entry)
    assert stored.kwargs == {'revision': 1}
    assert stored.last_run_at == NOW - timedelta(seconds=60)
    assert app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key) == NOW.timestamp()
    assert stored.first_run_kwargs == {}
    assert stored._strtobool(stored.run_immediately)
    assert app.redbeat_redis.sismember('run_immediately', entry.key)
    assert stored.is_due()[0]
    outgoing = next(stored)
    assert 'bootstrap' not in outgoing.kwargs
    assert not outgoing._strtobool(outgoing.run_immediately)
    finished = load(entry)
    assert not finished._strtobool(finished.run_immediately)
    assert not app.redbeat_redis.sismember('run_immediately', entry.key)


def test_repeated_deferred_requests_keep_earliest_due_and_latest_payload(app):
    entry = create_entry(app)
    for index, seconds in enumerate((20, 40, 10)):
        current = load(entry)
        current.kwargs = {'revision': index}
        current.request_run(NOW + timedelta(seconds=seconds))
        accepted_due = NOW + timedelta(seconds=min((20, 40, 10)[: index + 1]))
        assert (
            app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key)
            == accepted_due.timestamp()
        )
        assert load(entry).last_run_at == accepted_due - timedelta(seconds=60)
        assert load(entry)._strtobool(load(entry).run_immediately)
    assert load(entry).kwargs == {'revision': 2}
    assert set(app.redbeat_redis.hgetall(entry.key)) == {
        'definition',
        'meta',
        'jitter_fingerprint',
        'entry_id',
    }


@pytest.mark.parametrize('change_kwargs', [False, True])
def test_stale_request_preserves_fields_the_caller_did_not_edit(app, change_kwargs):
    entry = create_entry(app, kwargs={'payload': {'value': 'old'}}, options={'expires': 120})
    stale = load(entry)
    original_schedule = stale.schedule
    latest = load(entry)
    latest.kwargs = {'payload': {'value': 'new'}}
    latest.options = {'expires': 240}
    accepted_due = NOW + timedelta(seconds=10)
    latest.request_run(accepted_due)

    if change_kwargs:
        stale.kwargs['payload']['value'] = 'explicit edit'
    stale.request_run(NOW + timedelta(seconds=20))

    stored = load(entry)
    expected_kwargs = {'payload': {'value': 'explicit edit' if change_kwargs else 'new'}}
    assert stored.kwargs == stale.kwargs == expected_kwargs
    assert stored.options == stale.options == {'expires': 240}
    assert stored.last_run_at + stored.schedule.run_every == accepted_due
    assert stored.entry_id == entry.entry_id

    stored.kwargs['payload']['value'] = 'another edit'
    stored.update_definition()
    stale.request_run(NOW + timedelta(seconds=30))

    updated = load(entry)
    assert updated.kwargs == stale.kwargs == {'payload': {'value': 'another edit'}}
    assert updated.options == stale.options == {'expires': 240}
    assert updated.last_run_at + updated.schedule.run_every == accepted_due
    assert stale.schedule is original_schedule
    connection = app.redbeat_redis
    before = connection.hget(stale.key, 'definition')
    stale.update_definition()
    assert connection.hget(stale.key, 'definition') == before
    app.now = lambda: accepted_due
    assert next(stale).kwargs == updated.kwargs


@pytest.mark.parametrize('writer', ['save', 'reschedule'])
def test_timing_only_request_after_legacy_write_keeps_newer_payload_and_target(app, writer):
    entry = create_entry(app, options={'expires': 120})
    entry.options['expires'] = 240
    getattr(entry, writer)()

    newer = load(entry)
    newer.options['expires'] = 360
    newer.target = 'new target'
    newer.schedule = schedule(120, app=app)
    newer.reschedule()
    newer.request_run(NOW + timedelta(seconds=10))

    entry.request_run(NOW, run_immediately=True)

    stored = load(entry)
    assert stored.options == entry.options == {'expires': 360}
    assert stored.target == entry.target == 'new target'
    assert stored.schedule.run_every == entry.schedule.run_every == timedelta(seconds=120)
    assert entry.schedule.app is app
    assert next(entry).target == 'new target'


@pytest.mark.parametrize('field', ['args', 'kwargs', 'options', 'enabled'])
def test_stale_request_reserves_with_defaults_for_optional_legacy_fields(app, field):
    entry = create_entry(app)
    connection = app.redbeat_redis
    definition = json.loads(connection.hget(entry.key, 'definition'))
    del definition[field]
    connection.hset(entry.key, 'definition', json.dumps(definition))

    entry.request_run(NOW, run_immediately=True)

    stored = load(entry)
    assert next(stored).name == entry.name


def test_stale_request_normalizes_null_legacy_payload_fields(app):
    entry = create_entry(app, kwargs={'value': 'old'}, options={'expires': 120})
    newer = load(entry)
    newer.kwargs = None
    newer.options = None
    newer.save()

    entry.request_run(NOW, run_immediately=True)

    outgoing = next(load(entry))
    assert outgoing.kwargs == outgoing.options == {}


def test_stale_request_preserves_inserted_payload_when_legacy_fields_were_absent(app):
    entry = create_entry(app)
    connection = app.redbeat_redis
    definition = json.loads(connection.hget(entry.key, 'definition'))
    definition.pop('kwargs')
    definition.pop('options')
    connection.hset(entry.key, 'definition', json.dumps(definition))
    stale = load(entry)
    definition['kwargs'] = {'value': 'new'}
    definition['options'] = {'expires': 360}
    connection.hset(entry.key, 'definition', json.dumps(definition))

    stale.request_run(NOW, run_immediately=True)

    outgoing = next(load(entry))
    assert outgoing.kwargs == {'value': 'new'}
    assert outgoing.options == {'expires': 360}


@pytest.mark.parametrize('new_interval', [60, 120])
@pytest.mark.parametrize('request_seconds', [10, 40])
def test_refresh_preserves_pending_first_arguments_and_earliest_deadline(
    app, new_interval, request_seconds
):
    entry = create_entry(app, NOW + timedelta(seconds=20), first_run_kwargs={'bootstrap': 'first'})
    entry.kwargs = {'revision': 'latest'}
    entry.schedule = schedule(new_interval, app=app)
    entry.request_run(
        NOW + timedelta(seconds=request_seconds),
        fingerprint=entry.jitter_fingerprint,
        preserve_first_run_kwargs=True,
    )
    stored = load(entry)
    due = NOW + timedelta(seconds=min(20, request_seconds))
    assert stored.first_run_kwargs == {'bootstrap': 'first'}
    assert stored.kwargs == {'revision': 'latest'}
    assert stored.last_run_at + stored.schedule.run_every == due
    assert stored.total_run_count == 0
    app.now = lambda: due
    outgoing = next(stored)
    assert outgoing.kwargs == {'revision': 'latest', 'bootstrap': 'first'}
    assert load(entry).first_run_kwargs == {}
    assert load(entry).total_run_count == 1


def test_refresh_does_not_restore_already_consumed_first_arguments(app):
    entry = create_entry(app, first_run_kwargs={'bootstrap': 'first'})
    stale = load(entry)
    next(entry)
    stale.request_run(NOW + timedelta(seconds=20), preserve_first_run_kwargs=True)
    stored = load(entry)
    assert stored.first_run_kwargs == {}
    assert stored.total_run_count == 1
    app.now = lambda: NOW + timedelta(seconds=20)
    assert 'bootstrap' not in next(stored).kwargs


@pytest.mark.parametrize('writer', ['save', 'reschedule'])
@pytest.mark.parametrize('loaded', [False, True])
def test_legacy_immediate_write_does_not_inherit_a_managed_deadline(app, writer, loaded):
    original = create_entry(app, NOW + timedelta(seconds=20))
    if loaded:
        entry = load(original)
    else:
        entry = RedBeatSchedulerEntry(original.name, original.task, schedule(60, app=app), app=app)
    entry.run_immediately = True
    getattr(entry, writer)()
    stored = load(original)
    assert entry.jitter_fingerprint is None
    assert stored.jitter_fingerprint is None
    assert stored.entry_id == original.entry_id
    assert stored.is_due()[0]
    next(stored)
    assert load(original).last_run_at == NOW
    assert load(original).total_run_count == 1


@pytest.mark.parametrize('guarded_save', [False, True])
def test_definition_update_preserves_complete_pending_state(app, guarded_save):
    entry = create_entry(app)
    entry.request_run(NOW + timedelta(seconds=20))
    before = app.redbeat_redis.hgetall(entry.key)
    index = app.redbeat_conf.schedule_key
    score = app.redbeat_redis.zscore(index, entry.key) + 5
    app.redbeat_redis.zadd(index, {entry.key: score})
    entry.kwargs = {'value': 'updated'}
    entry.run_immediately = True
    if guarded_save:
        entry.save(guarded=True)
    else:
        entry.update_definition()
    after = app.redbeat_redis.hgetall(entry.key)
    assert after['meta'] == before['meta']
    assert after['jitter_fingerprint'] == before['jitter_fingerprint']
    assert app.redbeat_redis.zscore(index, entry.key) == score
    assert load(entry)._strtobool(load(entry).run_immediately)


@pytest.mark.parametrize('guarded_save', [False, True])
@pytest.mark.parametrize('pending', [False, True])
def test_only_guarded_save_restores_missing_score_from_current_deadline(app, pending, guarded_save):
    first_due = NOW + timedelta(seconds=40, microseconds=125000)
    entry = create_entry(app, first_due, first_run_kwargs={'bootstrap': 'first'})
    stale = load(entry)
    due = first_due
    if pending:
        due = NOW + timedelta(seconds=20, microseconds=250000)
        entry.request_run(due, preserve_first_run_kwargs=True)
    connection = app.redbeat_redis
    schedule_key = app.redbeat_conf.schedule_key
    before = connection.hgetall(entry.key)
    connection.zrem(schedule_key, entry.key)

    saved = stale.save(guarded=True) if guarded_save else stale.update_definition()

    assert saved is stale
    assert connection.hgetall(entry.key) == before
    expected_score = to_timestamp(due) if guarded_save else None
    assert connection.zscore(schedule_key, entry.key) == expected_score
    stored = load(entry)
    assert stored.last_run_at + stored.schedule.run_every == due
    assert not connection.sismember('run_immediately', entry.key)
    if not guarded_save:
        return
    scheduler = RedBeatScheduler(app, lazy=True, max_interval=3600)
    try:
        with patch.object(app, 'send_task') as publish:
            app.now = lambda: due - timedelta(microseconds=1)
            scheduler.tick()
            publish.assert_not_called()
            app.now = lambda: due
            scheduler.tick()
            publish.assert_called_once()
    finally:
        scheduler.close()


def test_guarded_save_without_timing_leaves_score_absent(app):
    entry = create_entry(app)
    connection = app.redbeat_redis
    schedule_key = app.redbeat_conf.schedule_key
    connection.hdel(entry.key, 'meta')
    connection.zrem(schedule_key, entry.key)

    entry.kwargs = {'updated': True}
    entry.save(guarded=True)

    assert load(entry).kwargs == {'updated': True}
    assert connection.hget(entry.key, 'meta') is None
    assert connection.zscore(schedule_key, entry.key) is None


@pytest.mark.parametrize('guarded_save', [False, True])
@pytest.mark.parametrize('denied', ['zscore', 'zadd', 'hset'])
def test_managed_write_with_restricted_permissions_on_real_redis(request, denied, guarded_save):
    standalone_app = request.getfixturevalue('redis_app')
    standalone_app.now = lambda: NOW
    entry = create_entry(standalone_app, kwargs={'value': 'old'})
    admin = standalone_app.redbeat_redis
    try:
        admin.execute_command(
            'ACL',
            'SETUSER',
            'definition-only',
            'on',
            'nopass',
            '~*',
            '+@all',
            f'-{denied}',
        )
    except ResponseError as error:
        if str(error).lower().startswith("unknown command 'acl'"):
            pytest.skip('The isolated Redis does not support ACLs')
        raise
    socket = admin.connection_pool.connection_kwargs['path']
    restricted = Redis(unix_socket_path=socket, username='definition-only', decode_responses=True)
    schedule_key = standalone_app.redbeat_conf.schedule_key
    score = admin.zscore(schedule_key, entry.key)
    before = admin.hgetall(entry.key)
    admin.zrem(schedule_key, entry.key)
    write = partial(entry.save, guarded=True) if guarded_save else entry.update_definition
    denied_write = denied == 'hset' or (guarded_save and denied == 'zadd')
    try:
        standalone_app.redbeat_redis = restricted
        entry.kwargs = {'value': 'new'}
        if denied_write:
            with pytest.raises(NoPermissionError):
                write()
        else:
            write()
    finally:
        standalone_app.redbeat_redis = admin
        restricted.close()
    if denied_write:
        assert admin.hgetall(entry.key) == before
    expected_score = score if guarded_save and not denied_write else None
    assert admin.zscore(schedule_key, entry.key) == expected_score
    assert load(entry).kwargs == {'value': 'old' if denied_write else 'new'}


@pytest.mark.parametrize('run_immediately', [False, True])
@pytest.mark.parametrize('loaded_request', [False, True])
def test_new_request_survives_older_reservation(app, run_immediately, loaded_request):
    entry = create_entry(app)
    if loaded_request:
        entry.request_run(NOW)
    stale = load(entry)
    current = load(entry)
    current.kwargs = {'value': 'new'}
    due = NOW if run_immediately else NOW + timedelta(seconds=20)
    current.request_run(due, run_immediately=run_immediately)
    before = app.redbeat_redis.hgetall(entry.key)
    score = app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key)
    with pytest.raises(ValueError):
        next(stale)
    after = app.redbeat_redis.hgetall(entry.key)
    assert after == before
    assert app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key) == score
    assert load(entry).total_run_count == 0
    app.now = lambda: NOW + timedelta(seconds=20)
    assert load(entry).is_due()[0]
    next(load(entry))
    assert not load(entry)._strtobool(load(entry).run_immediately)
    assert load(entry).total_run_count == 1


def test_identical_requested_runs_can_coalesce_without_additional_state(app):
    entry = create_entry(app, kwargs={'value': 'same'})
    due = NOW + timedelta(seconds=20)
    entry.request_run(due)
    stale = load(entry)
    load(entry).request_run(due)
    app.now = lambda: due

    next(stale)
    stored = load(entry)

    assert stored.last_run_at == due
    assert stored.total_run_count == 1
    assert not stored._strtobool(stored.run_immediately)
    assert set(app.redbeat_redis.hgetall(entry.key)) == {
        'definition',
        'meta',
        'jitter_fingerprint',
        'entry_id',
    }


@pytest.mark.parametrize('update_definition', [False, True])
def test_boolean_enabled_flag_remains_reservable_after_request_reload(app, update_definition):
    entry = create_entry(app)
    entry.enabled = True
    entry.request_run(NOW, run_immediately=True)
    if update_definition:
        current = load(entry)
        current.enabled = True
        current.kwargs = {'value': 'latest'}
        current.update_definition()
    current = load(entry)

    assert current.is_due()[0]
    outgoing = next(current)
    stored = load(entry)

    assert stored.total_run_count == 1
    assert stored._strtobool(stored.enabled)
    assert not stored._strtobool(stored.run_immediately)
    assert outgoing.kwargs == ({'value': 'latest'} if update_definition else {})


@pytest.mark.parametrize('reload_request', [False, True])
@pytest.mark.parametrize('enabled', [True, 'true', 'True'])
def test_request_reservation_compares_the_persisted_payload_representation(
    app, reload_request, enabled
):
    entry = create_entry(app, total_run_count=4)
    entry.args = ('argument',)
    entry.kwargs = {'values': (1, 2), 'observed_at': NOW}
    entry.enabled = enabled
    due = NOW + timedelta(seconds=20)
    entry.request_run(due)
    current = load(entry) if reload_request else entry
    app.now = lambda: due

    assert current.is_due()[0]
    next(current)
    stored = load(entry)

    assert stored.args == ['argument']
    assert stored.kwargs == {'values': [1, 2], 'observed_at': NOW}
    assert stored.last_run_at == due
    assert stored.total_run_count == 5
    assert not stored._strtobool(stored.run_immediately)


def test_disabled_entry_does_not_run_a_mature_request(app):
    entry = create_entry(app, enabled=False)
    entry.request_run(NOW, run_immediately=True)
    assert load(entry).is_due() == (False, 5.0)


def test_immediate_request_preserves_run_count(app):
    entry = create_entry(app, total_run_count=9)
    entry.request_run(NOW, run_immediately=True)
    assert load(entry).last_run_at == NOW - timedelta(seconds=60)
    assert load(entry).total_run_count == 9
    assert load(entry).is_due()[0]
    next(load(entry))
    assert load(entry).last_run_at == NOW
    assert load(entry).total_run_count == 10


def test_request_can_apply_new_interval_and_policy_together(app):
    entry = create_entry(app)
    entry.schedule = schedule(120, app=app)
    due = NOW + timedelta(seconds=20)
    with pytest.raises(ValueError, match='interval'):
        entry.request_run(due)
    entry.request_run(due, fingerprint='new-policy')
    stored = load(entry)
    assert stored.schedule.run_every == timedelta(seconds=120)
    assert stored.jitter_fingerprint == 'new-policy'
    app.now = lambda: due
    next(stored)
    assert (
        app.redbeat_redis.zscore(app.redbeat_conf.schedule_key, entry.key)
        == (due + timedelta(seconds=120)).timestamp()
    )


def test_request_watch_conflict_rechecks_immediate_priority(app):
    entry = create_entry(app)
    immediate = load(entry)
    pipeline_class = type(app.redbeat_redis.pipeline())
    execute = pipeline_class.execute
    attempts = []

    def conflict_once(pipe, *args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            with patch.object(pipeline_class, 'execute', execute):
                immediate.request_run(NOW, run_immediately=True)
        return execute(pipe, *args, **kwargs)

    with patch.object(pipeline_class, 'execute', conflict_once):
        entry.request_run(NOW + timedelta(seconds=20))
    assert len(attempts) == 2
    assert load(entry)._strtobool(load(entry).run_immediately)
    assert load(entry).last_run_at == NOW - timedelta(seconds=60)
    assert load(entry).is_due()[0]


def test_request_stops_after_three_conflicts_and_does_not_retry_missing_entry(app):
    entry = create_entry(app)
    pipeline_class = type(app.redbeat_redis.pipeline())
    execute = pipeline_class.execute
    attempts = []

    def conflict(pipe, *args, **kwargs):
        attempts.append(True)
        app.redbeat_redis.hset(entry.key, 'concurrent_value', str(len(attempts)))
        return execute(pipe, *args, **kwargs)

    with patch.object(pipeline_class, 'execute', conflict):
        with pytest.raises(WatchError):
            entry.request_run(NOW, run_immediately=True)
    assert len(attempts) == 3
    assert not load(entry)._strtobool(load(entry).run_immediately)
    entry.delete()
    with patch.object(pipeline_class, 'execute') as commit:
        with pytest.raises(KeyError):
            entry.request_run(NOW, run_immediately=True)
    commit.assert_not_called()
