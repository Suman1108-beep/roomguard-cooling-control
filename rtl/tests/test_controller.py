import unittest
import numpy as np
from roomguard.fixed import Candidate, pack_candidate, select_fixed, q16, dot_q12, Watchdog
from roomguard.link import FrameReceiver, encode_frame
from roomguard.plant import RoomPlant, VirtualDevices, Faults
from roomguard.control import RuleController, PredictiveController
from roomguard.boptest import BoptestClient


class FixedTests(unittest.TestCase):
    def test_rounding_does_not_admit_a_violation(self):
        for risk in [.199999, .2, .200001]:
            for margin in [-.000001, 0, .000001]:
                c = Candidate(2.9, risk, margin, 1)
                action, _ = select_fixed([pack_candidate(c)])
                self.assertEqual(bool(action), risk <= .2 and margin <= 0)

    def test_ties_and_bad_inputs(self):
        good = (2, 200, 0, 4)
        self.assertEqual(select_fixed([good, (2, 0, -1, 5)]), (4, 0))
        self.assertEqual(select_fixed([good], healthy=False), (0, 255))
        self.assertEqual(select_fixed([good], minimum_wh=0), (0, 255))
        for v in [float('nan'), float('inf')]:
            self.assertEqual(select_fixed([pack_candidate(Candidate(v, 0, 0, 1))]), (0, 255))
        self.assertEqual(select_fixed([pack_candidate(Candidate(1e10, 0, 0, 1))]), (0, 255))

    def test_fixed_sign_and_saturation(self):
        self.assertEqual(dot_q12([q16(1.5)], [q16(-2)]), q16(-3))
        self.assertEqual(dot_q12([32767] * 7, [32767] * 7), 32767)
        self.assertEqual(dot_q12([-32768] * 7, [32767] * 7), -32768)

    def test_timeout_boundary_and_recovery(self):
        w = Watchdog(3)
        self.assertEqual(w.step(True, 5, True), 5)
        self.assertEqual([w.step(False, 7, True) for _ in range(4)], [5, 5, 0, 0])
        self.assertEqual(w.step(True, 4, True), 4)
        self.assertEqual(w.step(True, 6, False), 0)


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(5, 50, -10, i + 1) for i in range(7)]

    def test_transport_rejects_corruption_reordering_and_staleness(self):
        receiver = FrameReceiver()
        p = encode_frame(1, 10, self.rows)
        self.assertEqual(receiver.receive(p, 10)['packed'], self.rows)
        with self.assertRaises(ValueError): receiver.receive(p, 10)
        with self.assertRaises(ValueError): receiver.receive(encode_frame(2, 10, self.rows), 11)
        with self.assertRaises(ValueError): receiver.receive(encode_frame(2, 12, self.rows), 11)
        corrupt = bytearray(encode_frame(2, 11, self.rows)); corrupt[20] ^= 1
        with self.assertRaises(ValueError): receiver.receive(corrupt, 11)
        self.assertEqual(receiver.receive(encode_frame(2, 11, self.rows), 11)['packed'], self.rows)

    def test_command_expiry_and_delayed_readback(self):
        d = VirtualDevices(1, Faults(delay_steps=1))
        np.testing.assert_equal(d.command(0, [1, 2]), [0, 0])
        np.testing.assert_equal(d.command(1, [0, 0]), [1, 2])
        np.testing.assert_equal(d.command(2, [0, 0]), [0, 0])
        d = VirtualDevices(1, Faults(delay_steps=4))
        for k in range(10):
            np.testing.assert_equal(d.command(k, [1, 2], expiry_steps=3), [0, 0])

    def test_missing_sensor_never_invents_initial_measurement(self):
        d = VirtualDevices(1, Faults(drop_probability=1))
        self.assertIsNone(d.observe(RoomPlant(1).observe()))

    def test_invalid_sensor_releases_rule_and_predictive_control(self):
        o = RoomPlant(1).observe()
        o.update(age=0,hour=14.,sample_time=0)
        o['temperature'][0] = float('nan')
        for ctl in [RuleController('feedback'), PredictiveController(None)]:
            np.testing.assert_equal(ctl.choose(o), [0,0])

    def test_truth_scoring_is_independent_of_false_vacancy(self):
        p = RoomPlant(1)
        for _ in range(120): p.step([0, 0])
        d = VirtualDevices(1, Faults(false_vacancy_probability=1))
        true = p.observe(); observed = d.observe(true)
        self.assertTrue(true['occupancy'].any())
        self.assertFalse(observed['occupancy'].any())
        np.testing.assert_equal(p.step([2, 2])['true_occupancy'], true['occupancy'])

    def test_five_minute_baseline_is_one_step(self):
        ctl, plant, active = RuleController('five_minute'), RoomPlant(8), 0
        d = VirtualDevices(1)
        for k in range(288):
            action = ctl.choose(d.observe(plant.observe()))
            active += int(np.any(action))
            plant.step(action)
        self.assertEqual(active, 1)


class ExposureTests(unittest.TestCase):
    def test_unoccupied_or_native_excursions_are_not_additional_exposure(self):
        class ConstantModel:
            def step(self, t, *args): return t.copy(), np.zeros(2)
        for hour, occupied in [(1., 0.), (9., 1.)]:
            ctl = PredictiveController(ConstantModel())
            first = dict(temperature=np.array([26.,26.]), power=np.zeros(2),
                         occupancy=np.full(2, occupied), outdoor=30., solar=0.,
                         hour=hour, sample_time=0)
            ctl.update_exposure(first)
            second = dict(first, hour=hour + 1/12, sample_time=1)
            ctl.update_exposure(second)
            np.testing.assert_equal(ctl.spent, [0,0])

    def test_only_estimated_increment_is_charged(self):
        class ConstantModel:
            def step(self, t, *args): return t.copy(), np.zeros(2)
        ctl = PredictiveController(ConstantModel())
        first = dict(temperature=np.array([26.,26.]), power=np.zeros(2),
                     occupancy=np.ones(2), outdoor=30., solar=0., hour=9., sample_time=0)
        ctl.update_exposure(first)
        ctl.update_exposure(dict(first, temperature=np.array([27.,26.]),
                                 hour=9+1/12, sample_time=1))
        np.testing.assert_allclose(ctl.spent,[.5/12,0])


class AdapterTests(unittest.TestCase):
    def test_explicit_native_release_and_kelvin_conversion(self):
        class Mock(BoptestClient):
            def request(self,method,endpoint,payload=None):
                if endpoint=='inputs':
                    return {'cool_u':dict(Unit='K',Minimum=280,Maximum=310),
                            'cool_activate':dict(Unit='1')}
                self.sent=payload
                return {'time':300}
        client=Mock('http://localhost:5000')
        with self.assertRaises(ValueError):client.advance(['cool'],[24],[1])
        client.validate_inputs(['cool'])
        client.advance(['cool'],[24],[1])
        self.assertAlmostEqual(client.sent['cool_u'],298.15)
        self.assertEqual(client.sent['cool_activate'],1)
        client.advance(['cool'],[24],[0])
        self.assertEqual(client.sent['cool_activate'],0)
        with self.assertRaises(ValueError):client.advance(['cool'],[24],[20])


if __name__ == '__main__': unittest.main()
