"""Small CPU-only acceptance fixture. No model, no benchmark and no upstream imports."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def replay(source, path, expected_profile):
    data = json.loads(path.read_text(encoding='utf8'))
    if data['source'] != digest(source) or data['profile'] != expected_profile:
        raise ValueError('wrong source or profile')
    if len(source) != len(data['rows']):
        raise ValueError('missing sessions')
    base, events, hard = 0, [], []
    for (sid, text), row in zip(source, data['rows']):
        cuts = row['bounds']
        if row['sid'] != sid or not cuts or any(type(x) is not int for x in cuts):
            raise ValueError('invalid session or offsets')
        if cuts != sorted(set(cuts)) or cuts[0] != 0 or cuts[-1] != len(text):
            raise ValueError('invalid hard anchors or interior cuts')
        if base or events:
            hard.append(base)
        for a,b in zip(cuts,cuts[1:]):
            events.append((sid,base+a,base+b,text[a:b]))
        base += len(text)
    return hard, events


def rejected(src, path, key):
    try:
        replay(src,path,key)
    except ValueError:
        return
    raise AssertionError('invalid fixture accepted')


def main():
    source = [('s1','甲🙂' * 50),('s2','B' * 80)]
    with TemporaryDirectory() as root:
        for profile, bounds in [('q25_05b_inst_SM',[[0,30,75,100],[0,45,80]]),
                                ('llama31_8b_inst_SC',[[0,100],[0,80]])]:
            # Deliberately invented offsets to test coordinates only.
            path=Path(root)/(profile+'.json')
            data={'source':digest(source),'profile':profile,
                  'rows':[{'sid':sid,'bounds':b} for (sid,_),b in zip(source,bounds)]}
            path.write_text(json.dumps(data),encoding='utf8')
            hard,ev=replay(source,path,profile)
            assert hard==[100] and ''.join(e[3] for e in ev)==''.join(t for _,t in source)
            assert [e[1] for e in ev]+[ev[-1][2]]==([0,30,75,100,145,180] if len(ev)==5 else [0,100,180])
            rejected(source,path,'wrong')
            rejected([('s1','Z'*100),source[1]],path,profile)
            data['rows'][0]['bounds'][-1]=99
            path.write_text(json.dumps(data),encoding='utf8')
            rejected(source,path,profile)
        print('PASS: two synthetic profiles, Unicode replay, hard anchors and stale-data rejection')


if __name__ == '__main__':
    main()
