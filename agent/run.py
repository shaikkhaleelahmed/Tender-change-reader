"""Replay two local tender cases and produce redacted metrics from actual SDK envelopes."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import argparse
import json
from collections import Counter
from statistics import median
from time import perf_counter
from model import Flan
from agent import load_examples,run
from tracing import init
from weights import REV
import sentry_sdk
import onnxruntime
import tokenizers

# Development replay labels for the two releases with explicit workbook requirements.
# These are used for reporting only. The agent never receives the answer key.
EXPECTED={'2026-12-22':'1.1','2026-12-24':'1.2'}

def measure(variant, decisions, groups):
    if len(groups)!=len(decisions):raise ValueError('Trace count mismatch')
    times=[]
    counts=Counter()
    model_times=[]
    traces=[]
    for row,spans in zip(decisions,groups):
        root=spans[0]
        if (root['attrs']['gen_ai.pipeline.name']!=variant or
            root['attrs']['tender.outcome']!=row['action'] or
            root['attrs']['tender.model_answer']!=row['answer']):
            raise ValueError('Unexpected SDK event ordering or mismatched outcome')
        if row['deadline_changed'] is not None:
            times.append(root['duration_ms'])
            expected=EXPECTED.get(row['day'])
            if expected and row['version']==expected:counts['found']+=1
            if expected and row['version']!=expected:counts['missed']+=1
            if not expected and row['action']=='replace':counts['false_alerts']+=1
        for event in spans:
            if event['status']!='ok':raise ValueError('Unexpected SDK error')
            attrs=event['attrs']
            operation=attrs['gen_ai.operation.name']
            counts[operation]+=1
            if operation=='text_completion':
                model_times.append(event['duration_ms'])
                for name in ['input_tokens','output_tokens','total_tokens']:
                    counts[name]+=attrs['gen_ai.usage.'+name]
        traces.append(dict(**row,spans=spans))
    return dict(variant=variant,roots=counts['invoke_agent'],tools=counts['execute_tool'],
        model_calls=counts['text_completion'],total_spans=sum(len(group) for group in groups),
        input_tokens=counts['input_tokens'],output_tokens=counts['output_tokens'],
        total_tokens=counts['total_tokens'],model_ms=model_times,amendment_ms=times,
        found=counts['found'],missed=counts['missed'],false_alerts=counts['false_alerts'],
        traces=traces)

def summarize(rows):
    first=rows[0]
    fixed=('roots','tools','model_calls','total_spans','input_tokens','output_tokens',
           'total_tokens','found','missed','false_alerts')
    if not all(all(row[k]==first[k] for k in fixed) for row in rows):
        raise ValueError('Model decisions or token counts varied between repeats')
    def med(values):
        return round(median(values),3)
    return {**{k:first[k] for k in fixed},
        'median_amendment_ms':med(t for row in rows for t in row['amendment_ms']),
        'median_model_ms':med(t for row in rows for t in row['model_ms']),
        'median_five_amendments_ms':med(sum(row['amendment_ms']) for row in rows),
        'median_latest_ms':med(row['amendment_ms'][-1] for row in rows),
        'hosted_model_fees_usd':0}

def benchmark(repeats=5):
    sink=init()
    notices=list(load_examples())
    t0=perf_counter()
    model=Flan()
    load_ms=round(1000*(perf_counter()-t0),3)
    batches={'full':[],'focused':[]}
    for round_no in range(repeats):
        order=list(batches)
        if round_no%2:order.reverse()
        for variant in order:
            decisions=[run(model,before,current,variant) for before,current in notices]
            reports=sink.drain()
            batches[variant].append(measure(variant,decisions,reports))
    return dict(
        platform={'sentry_sdk':sentry_sdk.VERSION,'onnxruntime':onnxruntime.__version__,
                  'tokenizers':tokenizers.__version__,'model':model.name,'revision':REV,
                  'provider':'CPUExecutionProvider','threads':1,'model_load_ms':load_ms,
                  'transport':'in-memory only','repetitions':repeats},
        summary={variant:summarize(rows) for variant,rows in batches.items()},
        first_replay={variant:rows[0]['traces'] for variant,rows in batches.items()},
        timings={variant:[{'amendment_ms':row['amendment_ms'],'model_ms':row['model_ms']}
                          for row in rows] for variant,rows in batches.items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,choices=range(1,21),default=5)
    args=parser.parse_args()
    data=benchmark(args.repeats)
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    (out/'replay.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(data['summary'],indent=2))
    print('Local Sentry SDK envelope replay complete. No data was sent.')
