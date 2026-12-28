"""Test results."""
import csv
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / 'results'

def rows(name, **filters):
    with (ROOT / (name + '.csv')).open(encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k,v in filters.items())]

def one(name, **filters):
    row, = rows(name, **filters)
    return row

class PaperResults(unittest.TestCase):
    def test_accuracy(self):
        for task, reference, count, score in [
            ('A', 'random_forest', 122, .1543),
            ('B', 'mlp', 124, .3760),
            ('C', 'transformer', 108, .9793),
        ]:
            r = one('paired', task=task, method='CORAL', reference=reference)
            self.assertEqual(int(r['vehicles']), count)
            self.assertEqual(sum(int(r[k]) for k in ('wins', 'ties', 'losses')), count)
            self.assertEqual(round(float(r['coral_mean']), 4), score)
            delta = float(r['coral_mean']) - float(r['reference_mean'])
            self.assertAlmostEqual(float(r['benefit']), delta if task == 'C' else -delta)

    def test_validation(self):
        seeds = rows('seeds')
        self.assertEqual(len(seeds), 4)
        for r in seeds:
            mean = sum(float(r[k]) for k in ('seed17', 'seed29', 'seed43')) / 3
            self.assertAlmostEqual(mean, float(r['mean_3seed']), delta=1e-6)
        self.assertEqual(len(rows('task_d')),9)
        self.assertEqual(len(rows('task_e')),10)

    def test_robustness(self):
        self.assertEqual(round(float(one('stability',invariant='g_hat')['icc1']),3),.935)
        self.assertEqual(round(float(one('outages',group='storage_throttle_B',method='CORAL',param='1x')['score']),4),.3849)

    def test_new_vehicles(self):
        self.assertEqual(one('coldstart',task='B',method='CORAL')['vehicles_evaluated'],'124')
        self.assertEqual(one('paired_coldstart',task='B')['vehicles'],'123')
        self.assertEqual(one('configuration',cohort='unseen_schema',method='CORAL')['vehicles'],'11')
        self.assertLess(max(float(r['max_abs_diff']) for r in rows('reindexing')), 0.000062)

    def test_efficiency(self):
        for plan, lat in [('P3', 423.2), ('P4', 203.4)]:
            self.assertEqual(round(float(one('latency',plan=plan,batch_size=32,width_group=0)['p99_ms']),1),lat)
        self.assertEqual(one('consistency',comparison='P4_vs_P1')['c_topk_exact_matches'],'889')
        self.assertEqual(len(rows('stream_latency')),2)

    def test_scalability(self):
        for r in rows('streaming'):
            rate = int(r['requests'])/float(r['sim_duration_s'])
            self.assertTrue(math.isclose(rate*float(r['period_seconds']),float(r['served_vehicles_per_period'])))
        p4=one('streaming',vehicles=1800,plan='P4')
        self.assertEqual(round(float(p4['served_vehicles_per_period'])),1376)
        self.assertEqual(round(float(p4['served_qps'])*10),2740)
        self.assertEqual(round(float(one('burst',vehicles=2000)['makespan_mean_ms'])/1000,2),13.11)

if __name__ == '__main__':
    unittest.main()
