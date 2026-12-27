"""Offline, read-only agent for a specific question about mandatory pricing schedules."""
from pathlib import Path
import json
import re
from tracing import AGENT,operation

ROOT=Path(__file__).resolve().parent
SAMPLES=ROOT/'samples'
QUESTION='\nDo tenderers have to use the new Pricing Schedules? Yes or no?'
TERM=re.compile(r'\b(?:tenderers?|bidders?|must|required|use|pricing|schedules?|workbook)\b',re.I)
REVISION=re.compile(r'\bpricing schedules?\s*[-–—]?\s*(?:version|v)\s*(\d+(?:\.\d+)*)\b',re.I)
OBLIGATION=re.compile(r'\b(?:must|shall|required to)\s+(?:use|submit|complete)\b',re.I)
PRICING=re.compile(r'\b(?:pricing schedules?|pricing workbook|price schedule)\b',re.I)
NEGATED=re.compile(r'\b(?:not|never|optional|no longer|unless|if)\b',re.I)

def load_examples(directory=SAMPLES):
    """Read only public notices, dates and document descriptions. Drop identifiers on input."""
    for filename in ('maldon.json','orchard.json'):
        data=json.loads((directory/filename).read_text(encoding='utf-8-sig'))
        prior=None
        for release in sorted(data['releases'],key=lambda r:r['date']):
            documents=release.get('docs') or []
            current={'day':release['date'][:10],
                'deadline':(release.get('bids'),release.get('questions')),
                'body':' '.join(release.get('changes') or []),
                'documents':list(documents.values() if isinstance(documents,dict) else documents)}
            yield prior,current
            prior=current

def focus(text):
    sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+',text.strip()) if s.strip()]
    def rank(sentence):
        # Recall mandatory verbs, then prefer broad lexical overlap and original order.
        terms={m.group(0).lower() for m in TERM.finditer(sentence)}
        return (bool(OBLIGATION.search(sentence) and PRICING.search(sentence)),len(terms))
    return max(sentences,key=rank,default='')

def schedules(documents):
    versions=[]
    for document in documents:
        if not re.search(r'^\s*(?:revised\s+)?pricing (?:workbook|schedules?)\b',document,re.I):
            continue
        versions.extend(REVISION.findall(document))
    return set(versions)

def as_label(text):
    answer=text.casefold().strip().rstrip('.')
    return answer if answer in ('yes','no') else 'unclear'

def run(model, prior, current, variant):
    if variant not in ('full','focused'):raise ValueError('Unknown variant')
    body=current['body']
    report={'day':current['day'],'variant':variant,'action':'initial','answer':'none',
            'version':None,'evidence':None,'deadline_changed':None}
    with operation('invoke_agent',AGENT,variant) as agent:
        # Only observed business outcomes and counts enter the trace.
        with operation('execute_tool','compare_notices',variant) as tool:
            changed=None if prior is None else prior['deadline']!=current['deadline']
            report['deadline_changed']=changed
            comparison='first' if changed is None else 'changed' if changed else 'unchanged'
            tool.set_attribute('tender.deadlines',comparison)
            tool.set_attribute('tender.text_present',bool(body))
        if prior is not None:
            query=body
            if variant=='focused':
                with operation('execute_tool','rank_clauses',variant) as tool:
                    query=focus(body)
                    tool.set_attributes({'tender.input_chars':len(body),'tender.output_chars':len(query)})
            if query:
                with operation('text_completion',model.name,variant,
                               **{'gen_ai.provider.name':'local_onnxruntime'}) as span:
                    result=model.infer(query+QUESTION)
                    label=as_label(result['answer']) if result['eos'] else 'unclear'
                    report['answer']=label
                    span.set_attributes({
                        'gen_ai.response.model':model.name,
                        'gen_ai.usage.input_tokens':result['input_tokens'],
                        'gen_ai.usage.output_tokens':result['output_tokens'],
                        'gen_ai.usage.total_tokens':result['input_tokens']+result['output_tokens'],
                        'tender.model_answer':label
                    })
            # In the original loop, a model negative bypasses document retrieval.
            # In the repaired loop, even a negative checks the attachment manifest.
            report['action']='monitor' if report['answer']=='no' else 'review'
            if report['answer']=='yes' or variant=='focused':
                with operation('execute_tool','check_workbook',variant) as tool:
                    previous=schedules(prior['documents'])
                    current_versions=schedules(current['documents'])
                    new=current_versions-previous
                    tool.set_attributes({'tender.new_versions':len(new),'tender.listed_versions':len(current_versions)})
                    if new or previous!=current_versions:
                        report['action']='review'
                if report['answer']=='yes':
                    with operation('execute_tool','verify_obligation',variant) as tool:
                        excerpt=focus(body)
                        named=set(REVISION.findall(excerpt))
                        corroborated=bool(len(new)==1 and not NEGATED.search(excerpt) and OBLIGATION.search(excerpt) and
                            PRICING.search(excerpt) and (not named or named==new))
                        tool.set_attribute('tender.corroborated',corroborated)
                        if corroborated:
                            report.update(action='replace',version=next(iter(new)),evidence=excerpt)
            if changed and report['action']=='monitor':report['action']='review'
        agent.set_attributes({'tender.outcome':report['action'],'tender.deadlines':comparison,
            'tender.model_answer':report['answer']})
    return report
