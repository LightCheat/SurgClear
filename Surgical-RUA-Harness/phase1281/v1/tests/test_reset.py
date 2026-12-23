import unittest
from phase1281.v1.common import OUT,load,record,sig
from phase1281.v1.protocol import verify,key

class Reset(unittest.TestCase):
    def test_metadata_only_and_rekey(self):
        cfg=verify()
        src=load(OUT/"scenes.json")
        diffs=load(OUT/"revision/reset.json")
        self.assertEqual([s["seed"] for s in cfg["fresh"]],[s["seed"] for s in src["selected"]])
        self.assertEqual(len(diffs),12)
        for k,d in enumerate(diffs):
            n=d["seed"]
            raw=src["records"][str(n)]
            expected=record(n)
            self.assertEqual(sig(raw),d["old"])
            self.assertEqual(raw["scene"],expected["scene"])
            self.assertEqual(sig(expected),d["new"])
            for x in d["diff"]:
                self.assertIn(x["path"],("state/episode","state/suction/episode","state/collision/episode"))
                self.assertEqual(x["from"],k+2)
                self.assertEqual(x["to"],2)
            state=raw["initial"]["state"]
            for item in (state,state["collision"],state["suction"]):
                item["episode"]=2
            self.assertEqual(sig(raw),sig(expected))
            for g in "AD":
                self.assertEqual("revision" in key(cfg,"fresh",g,n),bool(k))
            self.assertEqual(key(cfg,"fresh","A",n)["case"],key(cfg,"fresh","D",n)["case"])

