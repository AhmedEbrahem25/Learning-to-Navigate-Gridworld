import unittest
from agents import value_iteration
from environment import Gridworld, START
from experiment import rollout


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


if __name__ == "__main__":
    unittest.main()
