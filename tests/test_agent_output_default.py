"""Verify the shared reply default reaches actual dispatch, including optional stages."""
import inspect

import pytest

from mesh_jig import agent, anthropic_sweep, gauntlet, llm, sound_agent


def test_default_reaches_chat_payload_and_explicit_override_wins(monkeypatch):
    sent = []
    def stream(backend, messages, **kwargs):
        sent.append(llm.shape_payload(backend, messages, None, kwargs['max_tokens']))
        return {'message': {'role': 'assistant', 'content': 'done'}, 'usage': {}}
    monkeypatch.setattr(llm, 'chat_stream', stream)
    backend = llm.Backend('openrouter', llm.DEFAULT_URL, 'model', 'key')
    agent.chat_for(backend)([], [])
    agent.chat_for(backend, max_tokens=40000)([], [])
    assert [p['max_tokens'] for p in sent] == [120000, 40000]
    assert gauntlet.MAX_TOKENS == 120000
    assert inspect.signature(anthropic_sweep.chat_for).parameters['max_tokens'].default == 120000


@pytest.mark.parametrize('asked,expected', [(None, 120000), (40000, 40000)])
def test_game_driver_passes_and_records_default(tmp_path, monkeypatch, asked, expected):
    game_agent = pytest.importorskip('mesh_jig.game_agent')
    sent = []
    monkeypatch.setattr(agent, 'chat_for', lambda *a, **kw: sent.append(kw['max_tokens']))
    monkeypatch.setattr(game_agent, 'run', lambda *a, **kw: {'final': None})
    report, _ = game_agent.drive(tmp_path, llm.Backend('local', 'http://localhost/v1', 'm'), max_tokens=asked)
    assert sent == [expected]
    assert report['limits']['reply_tokens'] == expected


@pytest.mark.parametrize('asked,expected', [(None, 120000), (40000, 40000)])
def test_sound_driver_passes_default(tmp_path, monkeypatch, asked, expected):
    sent = []
    monkeypatch.setattr(agent, 'chat_for', lambda *a, **kw: sent.append(kw['max_tokens']))
    monkeypatch.setattr(sound_agent, 'run', lambda *a, **kw: {})
    sound_agent.drive(tmp_path, llm.Backend('local', 'http://localhost/v1', 'm'), max_tokens=asked)
    assert sent == [expected]
