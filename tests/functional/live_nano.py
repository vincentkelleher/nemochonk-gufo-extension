"""Loopback-only real inference checks; run with a loaded Nano server."""
import argparse
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=19485)
    p.add_argument('--tools', action='store_true')
    p.add_argument('--replay', action='store_true')
    p.add_argument('--cancel', action='store_true')
    opts = p.parse_args()
    root = f'http://127.0.0.1:{opts.port}/v1/'
    with urlopen(root + 'models', timeout=10) as r:
        model = json.load(r)['data'][0]['id']
    print('model:', model, flush=True)
    if 'nemochonk' not in model.lower() and model != 'model':
        raise ValueError('not a Nano server')
    def request(**extra):
        body = dict(model=model, messages=[dict(role='user', content='What is 2+2?')],
                    temperature=0, reasoning_effort='low', max_tokens=96)
        body.update(extra)
        req = Request(root + 'chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=360) as response:
            if not body.get('stream'):
                return json.load(response)
            result = ''
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                if line.strip() == b'data: [DONE]':
                    return result
                event = json.loads(line[5:])
                if event.get('choices'):
                    result += event['choices'][0]['delta'].get('content') or ''
            raise AssertionError('missing stream terminator')
    try:
        request(reasoning_effort='medium', max_tokens=1)
    except HTTPError as exc:
        print('unsupported effort:', exc.code, exc.read()[:200], flush=True)
        assert 400 <= exc.code < 500
    else:
        raise AssertionError('unsupported reasoning effort accepted')
    reply = request()
    answer = reply['choices'][0]['message']['content']
    print('answer:', answer, 'usage:', reply['usage'], flush=True)
    assert answer and '4' in answer and '[THINK]' not in answer
    if opts.replay:
        assert reply['usage']['cached_tokens'] == reply['usage']['prompt_tokens']
        print('restart reused full prefix', flush=True)
        return
    if opts.cancel:
        body = dict(model=model, messages=[dict(role='user', content='List the integers up to 1000.')],
                    temperature=0, reasoning_effort='high', max_tokens=300, stream=True)
        req = Request(root+'chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type':'application/json'})
        with urlopen(req, timeout=360) as response:
            for line in response:
                if line.startswith(b'data:') and (b'reasoning' in line or b'content' in line):
                    break
            else:
                raise AssertionError('no generation event to cancel')
        print('stream closed; inspect server cancellation logs',flush=True)
    assert request(stream=True) == answer
    print('streamed repeat matched', flush=True)
    if opts.tools:
        fn = dict(name='get_weather', description='Get weather', parameters={
            'type':'object', 'properties':{'city':{'type':'string'}}, 'required':['city']})
        reply = request(messages=[dict(role='user', content='Get weather for Paris.')],
                        tools=[dict(type='function',function=fn)],tool_choice='required',
                        parallel_tool_calls=False, max_tokens=160)
        choice = reply['choices'][0]
        print('tool finish:',choice['finish_reason'],'tokens:',reply['usage']['completion_tokens'],flush=True)
        assert choice['finish_reason'] == 'tool_calls', choice['finish_reason']
        assert len(choice['message']['tool_calls']) == 1
        call = choice['message']['tool_calls'][0]['function']
        print('tool:', call, flush=True)
        assert call['name'] == fn['name'] and json.loads(call['arguments']) == {'city':'Paris'}
        calls = choice['message']['tool_calls']
        # Synthetic tool result for protocol testing, not live weather.
        follow = request(messages=[dict(role='user', content='Get weather for Paris.'),
                                   dict(role='assistant', content='', tool_calls=calls),
                                   dict(role='tool', name='get_weather', tool_call_id=calls[0]['id'],
                                        content='Test reading: 17 degrees Celsius')],
                         tools=[dict(type='function',function=fn)],tool_choice='none', max_tokens=144)
        text = follow['choices'][0]['message']['content']
        print('tool result round-trip:', text, flush=True)
        assert text and '17' in text and '<|nano_call|>' not in text


if __name__ == '__main__':
    try:
        main()
    except HTTPError as exc:
        print(exc.code, exc.read()[:480])
        raise
