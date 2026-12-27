"""Real CPU inference and real Sentry SDK envelopes. Network forbidden during replay."""
import json
from contextlib import redirect_stdout
import io
import socket
import unittest
from unittest.mock import patch

import contest
from tracing import scrub
from run import Flan,init,measure,run,load_examples
from agent import focus,as_label,schedules,QUESTION

class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests=patch.object(socket.socket,'connect',side_effect=RuntimeError('No network allowed'))
        attempted=cls.requests.start()
        cls.addClassCleanup(cls.requests.stop)
        cls.addClassCleanup(attempted.assert_not_called)
        cls.sink=init()
        cls.model=Flan()
        cls.cases=list(load_examples())
        cls.rows={}
        for variant in ['full','focused']:
            rows=[run(cls.model,prior,current,variant) for prior,current in cls.cases]
            cls.rows[variant]=measure(variant,rows,cls.sink.drain())

    def test_same_dates_and_sample_counts(self):
        self.assertEqual(7,len(self.cases))
        self.assertEqual(2,sum(a is None for a,b in self.cases))
        self.assertTrue(all(a['deadline']==b['deadline'] for a,b in self.cases if a))

    def test_both_pipelines_use_real_model_with_exact_usage(self):
        for variant,value in [('full',710),('focused',236)]:
            report=self.rows[variant]
            self.assertEqual(value,report['input_tokens'])
            self.assertEqual(10,report['output_tokens'])
            self.assertEqual(value+10,report['total_tokens'])
            self.assertEqual(5,report['model_calls'])
            self.assertTrue(all(x>0 for x in report['model_ms']))

    def test_unchanged_deadline_cannot_clear_a_workbook_revision(self):
        full,focused=(self.rows[k]['traces'][5] for k in ('full','focused'))
        self.assertFalse(full['deadline_changed'])
        self.assertEqual(('no','monitor',None),(full['answer'],full['action'],full['version']))
        self.assertEqual(('yes','replace','1.2'),(focused['answer'],focused['action'],focused['version']))
        self.assertIn(focused['evidence'],self.cases[5][1]['body'])
        self.assertEqual('1.1',self.rows['focused']['traces'][4]['version'])
        self.assertEqual(0,self.rows['focused']['false_alerts'])
        self.assertEqual(['initial','monitor','monitor','monitor','replace','replace','initial'],
                      [r['action'] for r in self.rows['focused']['traces']])

    def test_sentry_spans_explain_the_missing_lookup(self):
        def actions(variant):
            return [s['attrs']['gen_ai.tool.name'] for s in self.rows[variant]['traces'][5]['spans']
                     if 'gen_ai.tool.name' in s['attrs']]
        self.assertEqual(actions('full'),['compare_notices'])
        self.assertEqual(actions('focused'),['compare_notices','rank_clauses','check_workbook','verify_obligation'])
        self.assertEqual([21,31],[x['total_spans'] for x in self.rows.values()])

    def test_no_identifiers_or_raw_context_in_redacted_trace(self):
        for report in self.rows.values():
            for row in report['traces']:
                payload=json.dumps(row['spans'])
                for value in ['trace_id','span_id','thread.id','process.command_args','server.address',
                              'Maldon','Orchard','user','Pricing Schedules','@',QUESTION]:
                    self.assertNotIn(value,payload)
                for span in row['spans']:
                    attrs=span['attrs']
                    self.assertEqual(attrs['sentry.op'],'gen_ai.'+attrs['gen_ai.operation.name'])
                    self.assertEqual('ok',span['status'])

    def test_new_attributes_require_explicit_approval(self):
        span = {"attributes": {
            "tender.outcome": "review",
            "tender.unreviewed": "drop me",
            "gen_ai.input.messages": "drop me",
            "process.command_args": "drop me",
        }}
        self.assertEqual({"tender.outcome": "review"}, scrub(span, {})["attributes"])

    def test_cancel_stops_before_sdk_initialization(self):
        # No destination or network transport is used, even if this test fails.
        with (
            redirect_stdout(io.StringIO()),
            patch.object(contest.sys.stdin, "isatty", return_value=True),
            patch.object(contest.sys.stdout, "isatty", return_value=True),
            patch.object(contest.getpass, "getpass", return_value="placeholder"),
            patch.object(contest, "project", return_value="test destination"),
            patch.object(contest, "Flan", return_value=self.model),
            patch.object(contest.sentry_sdk, "init") as initialize,
            patch.object(contest, "run") as infer,
        ):
            for response in ("", "send", "SEND "):
                with patch("builtins.input", return_value=response):
                    contest.main(["--hosted"])
            initialize.assert_not_called()
            infer.assert_not_called()

    def synthetic(self,text,version='2.4'):
        prior={'deadline':('same','same'),'documents':[]}
        current={'day':'2030-01-01','deadline':prior['deadline'],'body':text,
                 'documents':['Pricing workbook. Revised Pricing Schedules Version '+version]}
        result=run(self.model,prior,current,'focused')
        self.assertEqual(1,len(self.sink.drain()))
        return result

    def test_new_version_outside_development_examples(self):
        row=self.synthetic('Tenderers must use Pricing Schedules Version 2.4 when preparing and submitting their tender. The deadline remains unchanged.')
        self.assertEqual(('replace','2.4'),(row['action'],row['version']))

    def test_conflicting_versions_and_absent_text_go_to_review(self):
        for text in ['Tenderers must use Pricing Schedules Version 2.5 when preparing and submitting their tender.',
                     'The new schedule is optional. You may use the revised form if preferred.',
                     'Tenderers are not required to use Pricing Schedules Version 2.4. Remain on your existing version.',
                     '']:
            self.assertEqual('review',self.synthetic(text)['action'])

    def test_model_negative_on_a_paraphrase_still_routes_to_review(self):
        row=self.synthetic('New prices are due. Bidders shall submit the revised pricing workbook.')
        self.assertEqual('no',row['answer'])
        self.assertEqual('review',row['action'])

    def test_version_and_decimal_boundaries(self):
        self.assertEqual('Yes'.lower(),as_label('Yes.'))
        self.assertEqual('unclear',as_label('No answer.'))
        self.assertEqual({'1.12'},schedules(['Pricing workbook. Pricing Schedules Version 1.12.',
                                              'Tender Clarifications Version 1.99.']))
        self.assertIn('1.12',focus('Previous material. Tenderers must use Pricing Schedules Version 1.12. Dates unchanged.'))

    def test_budget_is_explicit(self):
        with self.assertRaisesRegex(ValueError,'512-token'):
            self.model.infer('sample '*600)

if __name__=='__main__':unittest.main(verbosity=2)
