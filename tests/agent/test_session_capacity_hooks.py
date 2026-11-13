"""Full current context metadata reaches observers without changing wire bytes."""
from copy import deepcopy
from types import SimpleNamespace

from agent.turn_api_request import _fire_pre_api_request_hook
from agent.usage_anchor import capture_usage_anchor


def fire(monkeypatch,messages,anchor,previous_route=None):
    calls=[]
    monkeypatch.setattr('hermes_cli.lifecycle.has_hook',lambda name:True)
    monkeypatch.setattr('hermes_cli.lifecycle.invoke_hook',lambda name,**kwargs:calls.append(kwargs))
    agent=SimpleNamespace(session_id='isolated',platform='cron',model='local',provider='qwen-a100',
        base_url='http://unused',api_mode='chat_completions',max_tokens=65536,tools=[],
        context_compressor=SimpleNamespace(context_length=1000000),_usage_anchor=anchor,
        _api_request_payload_for_hook=lambda value:{'redacted':True})
    agent._session_capacity_last_route=previous_route or ('qwen-a100','local','chat_completions','http://unused')
    wire={'messages':deepcopy(messages),'tools':[],'max_tokens':32768}
    before=deepcopy(wire)
    _fire_pre_api_request_hook(agent,wire,wire['messages'],[],messages=messages,
        original_user_message='current',approx_tokens=84000,total_chars=1,retry_count=0,
        api_call_count=2,api_request_id='isolated:api:2',api_start_time=1,
        effective_task_id='isolated',turn_id='turn')
    assert wire==before
    assert len(calls)==1
    return calls[0]


def test_provider_anchor_and_active_window_output_reach_same_request_hook(monkeypatch):
    messages=[{'role':'user','content':'same frozen input'}]
    anchor=capture_usage_anchor(200000,1000,messages)
    metadata=fire(monkeypatch,messages,anchor)
    assert metadata['approx_input_tokens']==84000
    assert metadata['context_pressure_tokens']==201000
    assert metadata['context_pressure_basis']=='provider_usage_anchor_plus_delta'
    assert metadata['context_window_tokens']==1000000
    assert metadata['context_max_output_tokens']==32768
    changed=fire(monkeypatch,messages,anchor,('other','other-model','chat_completions','http://other'))
    assert changed['context_pressure_tokens']<201000
    assert changed['context_pressure_basis']=='native_route_changed_or_unverified_request_estimate'


def test_compacted_messages_invalidate_old_anchor_and_report_smaller_current_context(monkeypatch):
    original=[{'role':'user','content':'old frozen input'}]
    anchor=capture_usage_anchor(260000,1000,original)
    metadata=fire(monkeypatch,[{'role':'user','content':'new compacted input'}],anchor)
    assert 0<metadata['context_pressure_tokens']<1000
    assert metadata['context_pressure_basis']=='native_route_request_estimate'
