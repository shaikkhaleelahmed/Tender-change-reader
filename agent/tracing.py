"""Sentry instrumentation, explicit span allowlist and the default offline transport."""
from contextlib import contextmanager
import os
import threading
import sentry_sdk
from sentry_sdk.transport import Transport

AGENT='Tender change reader'
ALLOWED={
    'sentry.op','gen_ai.operation.name','gen_ai.agent.name','gen_ai.pipeline.name',
    'gen_ai.tool.name','gen_ai.request.model','gen_ai.response.model',
    'gen_ai.provider.name','gen_ai.usage.input_tokens','gen_ai.usage.output_tokens',
    'gen_ai.usage.total_tokens',
    'tender.deadlines', 'tender.text_present', 'tender.input_chars', 'tender.output_chars',
    'tender.model_answer', 'tender.new_versions', 'tender.listed_versions',
    'tender.corroborated', 'tender.outcome',
}
def safe(name):
    return name in ALLOWED

def scrub(span,hint):
    # Remove SDK-added machine, thread and command-line metadata.
    span['attributes']={k:v for k,v in span.get('attributes',{}).items() if safe(k)}
    return span

class MemoryOnly(Transport):
    """Read SDK-generated span envelopes. Strip transient SDK linkage before returning metrics."""
    def __init__(self):
        super().__init__()
        self.pending=[]
        self.guard=threading.Lock()

    def capture_envelope(self,envelope):
        with self.guard:
            for item in envelope.items:
                if item.type!='span':continue
                for raw in item.payload.json['items']:
                    attrs={k:v['value'] for k,v in raw.get('attributes',{}).items() if safe(k)}
                    self.pending.append(dict(name=raw['name'],status=raw['status'],
                        trace=raw['trace_id'],span=raw['span_id'],parent=raw.get('parent_span_id'),
                        start=float(raw['start_timestamp']),end=float(raw['end_timestamp']),attrs=attrs))

    def drain(self):
        sentry_sdk.flush(timeout=5)
        with self.guard:
            events,self.pending=self.pending,[]
        groups={}
        for e in events:groups.setdefault(e['trace'],[]).append(e)
        reports=[]
        for group in groups.values():
            roots=[e for e in group if not e['parent']]
            if len(roots)!=1:raise RuntimeError('Expected one root agent span per trace')
            root=roots[0]
            if root['attrs']['sentry.op']!='gen_ai.invoke_agent':
                raise RuntimeError('Unexpected Sentry root operation')
            records=[]
            for e in sorted(group,key=lambda a:a['start']):
                if e is not root and e['parent']!=root['span']:
                    raise RuntimeError('Model and tool spans must be direct children of the agent')
                records.append(dict(name=e['name'],status=e['status'],
                    start_ms=round(1000*(e['start']-root['start']),3),
                    duration_ms=round(1000*(e['end']-e['start']),3),attrs=e['attrs']))
            reports.append(records)
        return reports

def init():
    os.environ.pop('SENTRY_PRINT_ENVELOPES', None)
    sink=MemoryOnly()
    sentry_sdk.init(dsn='', transport=sink, traces_sample_rate=1.0,
        auto_session_tracking=False, default_integrations=False, auto_enabling_integrations=False,
        send_client_reports=False, environment='offline', release='local', server_name='local',
        debug=False, spotlight=False, before_send_span=scrub, before_send=lambda event, hint: None)
    if sentry_sdk.get_client().transport is not sink:
        raise RuntimeError('Offline transport required')
    return sink

@contextmanager
def operation(kind, name, pipeline, **attrs):
    if kind=='invoke_agent':
        sentry_sdk.new_trace()
    role={'invoke_agent':'gen_ai.agent.name','execute_tool':'gen_ai.tool.name',
          'text_completion':'gen_ai.request.model'}[kind]
    attributes={'sentry.op':'gen_ai.'+kind,'gen_ai.operation.name':kind,
                'gen_ai.agent.name':AGENT,'gen_ai.pipeline.name':pipeline,
                role:name,**attrs}
    with sentry_sdk.start_span(name=kind+' '+name,attributes=attributes) as span:
        yield span
