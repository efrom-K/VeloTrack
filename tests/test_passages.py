import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"frontend"))
from passages import Line, PassageCounter


def box(x,y=.5):
    return (x-.05,y-.04,x+.05,y+.04)


class PassageTests(unittest.TestCase):
    def test_simultaneous_opposing_passes(self):
        c = PassageCounter(Line())
        for i in range(11):
            a=.25+.05*i
            seen=c.update(i*.2,[box(a,.35),box(1-a,.65)][::1 if i%2 else -1])
            self.assertEqual(len(seen),2)
        self.assertEqual(sorted(e.direction for e in c.events),["left-to-right","right-to-left"])
        self.assertEqual(len({e.track_id for e in c.events}),2)

    def test_gap_duplicate_hysteresis_and_reversal(self):
        c=PassageCounter(Line())
        arr=[.4,.45,None,.50,.506,.54,.56,.52,.49,.45]
        for i,x in enumerate(arr):
            c.update(i*.2, [] if x is None else [box(x),box(x+.001)])
        self.assertEqual([(e.track_id,e.direction) for e in c.events],[(1,"left-to-right")])

    def test_touch_and_exit_reentry(self):
        c=PassageCounter(Line("horizontal",.35))
        for t,y in ((0,.30),(.2,.35),(.4,.30),(1.6,.39),(1.8,.34),(2,.29)):
            current=c.update(t, [box(.5,y)])
        self.assertEqual(current[0].id,2)
        self.assertEqual([(e.track_id,e.direction) for e in c.events],[(2,"bottom-to-top")])

    def test_expired_tracks_are_not_bridged(self):
        c=PassageCounter(Line())
        c.update(0,[box(.45)])
        self.assertEqual(c.update(1.4,[box(.55)])[0].id,2)
        self.assertFalse(c.events)

    def test_reject_bad_frames_without_inventing_counts(self):
        c=PassageCounter(Line())
        self.assertFalse(c.update(0,[(1,0,0,0),(float("nan"),0,1,1)]))
        with self.assertRaises(ValueError): c.update(0,[])
        with self.assertRaises(ValueError): Line("vertical",.999)

if __name__=="__main__":
    unittest.main()
