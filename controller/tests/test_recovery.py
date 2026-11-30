import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from control import ExposureState, thermal_features, H
from recovery_control import RecoveryMPC, candidate_actions, envelope_discomfort, recovery_setpoint


class RecoveryTests(unittest.TestCase):
    def test_uncertainty_cannot_reduce_scored_discomfort(self):
        t=np.linspace(20, 28, 100)
        self.assertTrue(np.all(envelope_discomfort(t, .4, .8) >= envelope_discomfort(t, 0, 0)))
        self.assertTrue(np.all(envelope_discomfort(t, .8, 1.6) >= envelope_discomfort(t, .4, .8)))

    def test_backup_respects_inactive_equipment_and_cold_room(self):
        t=np.array([21., 24.8]); exposure=np.array([1., 0.])
        np.testing.assert_allclose(recovery_setpoint(pd.Timestamp('2020-02-12 12:00'),t,exposure,.25),[23.9,23.3])
        np.testing.assert_allclose(recovery_setpoint(pd.Timestamp('2020-02-12 23:00'),t,exposure,.25),[29.4,29.4])

    def test_common_action_search_budget(self):
        a,d=candidate_actions()
        self.assertEqual(a.shape,(126,36,5))
        self.assertEqual(set(d),{3,6,12})
        for plan,duration in zip(a,d):
            self.assertTrue(np.all(plan[duration:]==0))
        self.assertTrue(any(np.all(v[:3]==-.6) for v in a))

    def test_exhausted_allowance_cannot_be_reset_by_candidate_search(self):
        m=RecoveryMPC.__new__(RecoveryMPC)
        clock=pd.Timestamp('2020-02-12 12:00'); t=np.full(5,24.)
        f=thermal_features(t,t,t,np.ones(5),25.,0.,clock,t)
        m.coef=np.zeros((5,6,len(f)));m.intercept=np.zeros((5,6))
        m.mean=np.zeros(len(f));m.scale=np.ones(len(f));m.mass=t.copy();m.weather_history={}
        m.state=ExposureState();m.state.visit[:]=.5
        m.policy='recovery_budget';m.budget=.25;m.price_weight=2
        m.lower=np.zeros((H,5));m.upper=np.zeros((H,5));m.forecast_room_coverage=5
        m.scenarios=lambda ts,o: np.ones((32,H,5))
        command,diag=m.choose(clock,t,t,np.ones(5),25.,0.)
        self.assertFalse(diag['feasible'])
        self.assertGreaterEqual(diag['predicted_risk'],.5)
        np.testing.assert_allclose(m.state.visit,.5)
        self.assertTrue(np.isfinite(command).all())


if __name__=='__main__':unittest.main()
