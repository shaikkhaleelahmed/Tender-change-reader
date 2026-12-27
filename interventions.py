"""Run the four combinations of prompt selection and document checking.
Use Python after installing the dependencies and model in agent/ per README.
The in-memory spans for the mixed policies label the outer tool loop, not the
prompt. Report the actual model input separately. No project DSN is used.
"""
import json, socket, sys
from pathlib import Path
from unittest.mock import patch
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here/'agent'/'vendor'), str(here/'agent')]
from agent import run, load_examples, focus, QUESTION
from model import Flan
from tracing import init

class Prompt:
    def __init__(self, model, text):
        self.model = model
        self.name = model.name
        self.text = text
    def infer(self, requested):
        # Intervene only at the model boundary. Keep the loop and its tools intact.
        assert requested.endswith(QUESTION)
        return self.model.infer(self.text + QUESTION)

def experiment():
    model = Flan()
    sink = init()
    examples = list(load_examples())
    prior, actual = examples[5]
    assert actual['day']=='2026-12-24'
    cases=[
        ('Actual notice', prior, actual),
        ('New wording',prior,dict(actual,body='New prices are due. Bidders shall submit the revised pricing workbook.')),
        ('Version conflict',prior,dict(actual,body='Tenderers must use Pricing Schedules Version 2.5 when preparing and submitting their tender.')),
        ('No new file',prior,dict(actual,documents=prior['documents'])),
    ]
    rows=[]
    for name,old,new in cases:
        case = {'name':name,'sentence':focus(new['body']), 'observations':[]}
        for short in [False,True]:
            text = case['sentence'] if short else new['body']
            for always in [False,True]:
                r=run(Prompt(model,text),old,new,'focused' if always else 'full')
                spans,=sink.drain()
                m,=[s['attrs'] for s in spans if s['name'].startswith('text_completion ')]
                lookup=any(s['name']=='execute_tool check_workbook' for s in spans)
                assert lookup==(always or r['answer']=='yes')
                case['observations'].append(dict(short=short,always=always,lookup=lookup,
                    answer=r['answer'],action=r['action'],version=r['version'],
                    input=m['gen_ai.usage.input_tokens'],output=m['gen_ai.usage.output_tokens']))
        rows.append(case)
    assert [x['action'] for x in rows[0]['observations']]==['monitor','review','replace','replace']
    assert [x['input'] for x in rows[0]['observations']]==[207,207,37,37]
    assert [x['action'] for x in rows[1]['observations']][2:]==['monitor','review']
    for c in rows[2:]:
        assert all(x['action']!='replace' for x in c['observations'])
    return rows

if __name__=='__main__':
    with patch.object(socket.socket,'connect',side_effect=RuntimeError('No network allowed')) as connections:
        result=experiment()
        connections.assert_not_called()
    (here/'interventions.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    for c in result:
        print(c['name'], [(r['answer'], r['action'], r['input']) for r in c['observations']])
