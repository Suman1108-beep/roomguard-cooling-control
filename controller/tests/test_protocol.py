import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from prepare_data import features, targets, split_mask, boundaries
from control import ExposureState


class ProtocolTests(unittest.TestCase):
    def test_future_changes_cannot_change_features(self):
        index=pd.date_range('2020-01-01',periods=150,freq='5min')
        a=pd.Series(np.arange(150)%2,index=index,dtype=float);b=a.copy();b.iloc[80:]=1-b.iloc[80:]
        np.testing.assert_allclose(features(a)[:80],features(b)[:80],equal_nan=True)

    def test_targets_start_after_last_observation(self):
        s=pd.Series(np.arange(100),index=pd.date_range('2020-01-01',periods=100,freq='5min'))
        np.testing.assert_equal(targets(s)[10],np.arange(11,47))

    def test_split_does_not_cross_boundary(self):
        idx=pd.date_range('2020-01-01',periods=600,freq='5min')
        m=split_mask(idx,[('2020-01-01','2020-01-02')])
        self.assertGreaterEqual(idx[m].min()-pd.Timedelta(minutes=115),pd.Timestamp('2020-01-01'))
        self.assertLess(idx[m].max()+pd.Timedelta(minutes=180),pd.Timestamp('2020-01-02'))

    def test_unknown_is_not_vacancy(self):
        s=pd.Series(np.ones(80),index=pd.date_range('2020-01-01',periods=80,freq='5min'))
        s.iloc[30]=np.nan
        self.assertTrue(np.isnan(features(s)[30:54,:24]).any(axis=1).all())

    def test_original_test_stays_sealed(self):
        self.assertEqual(boundaries('07',None,None)['sealed_test'][0][0],'2020-02-24')

    def test_visit_budget_carries_across_midnight(self):
        state=ExposureState(n=1)
        state.update(pd.Timestamp('2020-01-01 23:55'),[1],[26])
        state.update(pd.Timestamp('2020-01-02 00:00'),[1],[26])
        self.assertAlmostEqual(state.visit[0],2/12)
        self.assertAlmostEqual(state.daily[0],1/12)

    def test_unknown_or_one_vacant_bin_cannot_reset_visit(self):
        state=ExposureState(n=1)
        state.update(pd.Timestamp('2020-01-01 12:00'),[1],[26])
        state.update(pd.Timestamp('2020-01-01 12:05'),[0],[24])
        state.update(pd.Timestamp('2020-01-01 12:10'),[np.nan],[24])
        self.assertAlmostEqual(state.visit[0],1/12)
        state.update(pd.Timestamp('2020-01-01 12:15'),[0],[24])
        state.update(pd.Timestamp('2020-01-01 12:20'),[0],[24])
        self.assertEqual(state.visit[0],0)


if __name__=='__main__':unittest.main()
