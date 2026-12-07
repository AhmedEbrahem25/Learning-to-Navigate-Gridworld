import unittest
from random import Random
from agents import value_iteration
from environment import Gridworld, NEW_STARTS, START
from experiment import rollout
from robustness import CONDITIONS


class GameTests(unittest.TestCase):
    def setUp(self):
        self.env = Gridworld()
        self.env.reset()

    def test_wall_and_boundary(self):
        self.assertEqual(self.env.step(0)[:2], (START, -1))
        self.env.step(1)
        self.assertEqual(self.env.step(2)[:2], ((0, 1, False), -1))

    def test_coin_once(self):
        rewards = [self.env.step(a)[1] for a in [1,1,1,1,3,1]]
        self.assertEqual(rewards, [-1,-1,-1,4,-1,-1])
        self.assertEqual(self.env.reset(), START)

    def test_timeout(self):
        for _ in range(50):
            _, _, goal, timeout = self.env.step(0)
        self.assertEqual((goal, timeout), (False, True))
        with self.assertRaises(RuntimeError):
            self.env.step(2)

    def test_planner_and_goal(self):
        table, delta = value_iteration()
        reward, success, path = rollout(table)
        self.assertEqual((reward, success, len(path)-1, path[-1]), (17, True, 8, (4,4,True)))
        self.assertLess(delta[-1], 1e-8)

    def test_seeded_planner(self):
        traces = []
        for seed in range(5):
            table, changes = value_iteration(seed)
            self.assertEqual(rollout(table)[:2], (17, True))
            traces.append(changes[0])
        self.assertEqual(len(set(traces)), 5)

    def test_new_starts(self):
        env = Gridworld(**CONDITIONS["New starts"], rng=Random(4))
        draws = {env.reset() for _ in range(400)}
        self.assertEqual(draws, set(NEW_STARTS))
        self.assertNotIn(START, draws)

    def test_smaller_coin_changes_only_first_pickup_reward(self):
        variant = Gridworld(**CONDITIONS["Smaller coin"])
        variant.reset()
        for step, action in enumerate([1,1,1,1,3,1,2,2,2,2]):
            s, r, goal, timeout = self.env.step(action)
            self.assertEqual(variant.step(action), (s, r-4 if step == 3 else r, goal, timeout))

    def test_slips_are_perpendicular_and_repeatable(self):
        def moves():
            env = Gridworld(slip_probability=1.0, rng=Random(9))
            destinations = []
            for _ in range(40):
                env.reset()
                destinations.append(env.step(1)[0])
            return destinations
        self.assertEqual(moves(), moves())
        self.assertEqual(set(moves()), {START, (1, 0, False)})


if __name__ == "__main__":
    unittest.main()
