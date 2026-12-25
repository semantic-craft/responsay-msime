#!/usr/bin/env python3
"""验证盲测生成、配对缺行、同句等权和延迟边界，仅用人工构造的回放。"""

import csv
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import sentence_advance_report as report
import sentence_cases as cases
import sentence_trace_report as trace


ROW = dict(id="demo", target_index=3,
           tokens="我=wo 觉得=jue'de 最=zui 重要=zhong'yao 的=de 是=shi 打字=da'zi 的=de "
                  "时候=shi'hou 不用=bu'yong 停下来=ting'xia'lai")


def generated(source=ROW):
    return {row[1]: dict(zip(cases.HEADER, row)) for row in cases.heldout_cases(source)}


def attempt(text, letters="pin"):
    return report.Attempt(text, letters, [1], 1, 1, 1, False, False)


class SentenceCases(unittest.TestCase):
    def test_operations_are_on_original_words(self):
        data = generated()
        for count in (2, 3):
            for scope in ("", "Cross"):
                centered = data[f"neighbor{scope}{count}"]
                edge = data[f"edge{scope}{count}"]
                self.assertEqual(centered["typed"], edge["typed"])
                self.assertEqual(set(centered["dx"].split(",")), {"0"})
                dx = list(map(int, edge["dx"].split(",")))
                self.assertEqual(sum(x != 0 for x in dx), count)
                for i, x in enumerate(dx):
                    self.assertEqual(x, 9 * (cases.KEYS.index(edge["clean"][i]) -
                                             cases.KEYS.index(edge["typed"][i])))
                drop = data[f"dropPlus{scope}{count - 1}"]
                self.assertEqual(drop["edits"].count("drop"), 1)
                self.assertEqual(len(drop["typed"]), len(drop["clean"]) - 1)
                mixed = data[f"swapMix{scope}{count}"]
                self.assertEqual(mixed["family"], "mixed")
                self.assertEqual(mixed["affected"], count + 1)
                self.assertEqual(data[f"swap{scope}{count}"]["affected"], 2 * count)
        spans = []
        for i, token in enumerate(ROW["tokens"].split()):
            spans.extend([i] * len(token.split("=")[1].replace("'", "")))
        for case in data.values():
            self.assertEqual(cases.distance(case["clean"], case["typed"]), case["errors"])
            self.assertEqual(case["target"], "重要")
            owners = set()
            for edit in filter(None, case["edits"].split(",")):
                site, op = edit.split(":")
                i = int(site)
                owners.add(spans[i])
                if op == "swap":
                    self.assertEqual(spans[i], spans[i + 1])
            if case["scope"] == "same":
                self.assertEqual(owners, {3})
            else:
                self.assertEqual(len(owners), case["errors"])

    def test_boundaries_and_short_word(self):
        short = generated(dict(ROW, target_index=6))
        self.assertNotIn("swap3", short)
        self.assertIn("neighbor3", short)
        self.assertIn("swapMix3", short)
        long = generated(dict(ROW, target_index=12, tokens="中=zhong " * 12 + "重要=zhong'yao 吗=ma"))
        self.assertIn("63:swap", long["swap3"]["edits"])
        with self.assertRaises(ValueError):
            generated(dict(ROW, target_index=-1))

    def test_compact_replay_redacts_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.tsv"
            path.write_text("id\ttarget_index\ttokens\n" + "demo\t3\t" + ROW["tokens"] + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cases.generate(path, "compact", True)
        rows = list(csv.DictReader(io.StringIO(buf.getvalue()), delimiter="\t"))
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual({k for k, v in row.items() if v}, {"typed", "dx"})
            self.assertEqual(len(row["typed"]), len(row["dx"].split(",")))


class TraceScoring(unittest.TestCase):
    def test_anonymous_legacy_and_complete_replays_match_the_samples(self):
        old = ["法系", "edge2", "faxi", "dazi", "0", "old"]
        self.assertEqual(cases.replay_row(old), ("", "", "", "dazi", "", "", "9,0,9,0"))
        self.assertEqual(cases.replay_row(old + ["0,0,-9,0"])[6], "0,0,-9,0")
        self.assertEqual(cases.replay_row(["法系", "clean"] + old[2:])[6], "0,0,0,0")
        for row in (old + ["0"], old + ["0,0,0,12"], old[:3] + ["da", "0", "old"]):
            with self.assertRaises(ValueError):
                cases.replay_row(row)

    def test_offline_ranking_is_never_mistaken_for_ready_evidence(self):
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest) / "rows.tsv"
            refs = [["法系", "edge2", "faxi", "dazi"]]
            fields = ["法系", "1,2,3,4", "faxi", "法系", "0", "", "false", "1",
                      "false", "3", "1", "dazi"]
            path.write_text("\t".join(fields + ["offline"]) + "\n")
            self.assertIn(1, trace.attempts(path, refs, offline=True))
            with self.assertRaises(ValueError):
                trace.attempts(path, refs)
            with self.assertRaises(ValueError):
                report.load_attempts(path, [dict(typed="dazi")])
            path.write_text("\t".join(fields + ["headOnly"]) + "\n")
            with self.assertRaises(ValueError):
                trace.attempts(path, refs, offline=True)
            attempt = trace.attempts(path, refs)[1]
            self.assertEqual(trace.deadline("打字", "dazi", attempt), "wrongReading")
            self.assertEqual(trace.deadline("法西", "faxi", attempt), "insufficient")
            self.assertEqual(trace.deadline("法系", "faxi", attempt), "correct")
            for stage in ("early", "forecast", "current", "main", "prefix"):
                path.write_text("\t".join(fields + [stage]) + "\n")
                self.assertEqual(trace.attempts(path, refs)[1][-1], stage)


    def test_final_reserve_and_tied_homophones(self):
        graph = [["READ", "wen'ta", "问他", "[]"], ["KEEP", "1", "问"],
                 ["RANK", "2", "7", "false", "吻她"], ["HOLD", "2", "吻她"]]
        candidate = ["问她", "10,20", "wenta", "问她", "4", "问她|吻他|问她"]
        d = trace.analysis("吻她", "wenta", candidate, graph)
        self.assertEqual(d["offline"], "finalPrune")
        self.assertEqual(d["lastKept"], 2)
        self.assertEqual(d["firstMissing"], 1)
        self.assertEqual(trace.nearest("吻她", candidate[5].split("|")),
                         [["吻他", [2]], ["问她", [1]]])
        self.assertEqual(trace.nearest("吻她", ["", "他"]), [])
        self.assertEqual(trace.deadline("吻她", "wenta", candidate), "notInPool")
        self.assertEqual(trace.deadline("吻她", "wenta", None), "noResult")
        candidate[5] += "|吻她"
        self.assertEqual(trace.deadline("吻她", "wenta", candidate), "inPoolWrong")
        candidate[2] = "wonta"
        self.assertEqual(trace.deadline("吻她", "wenta", candidate), "wrongReading")

    def test_lost_prefix_and_unknown_status(self):
        graph = [["READ", "shi'yan", "实验", "[]"], ["HOLD", "1", "试"]]
        candidate = ["实验", "", "shiyan", "实验", "", "实验"]
        for rank, expected in [(None, "missingJob"), ("true", "filtered"), ("false", "cut")]:
            more = [["RANK", "2", "26", rank, "试验"]] if rank else []
            d = trace.analysis("试验", "shiyan", candidate, graph + more)
            self.assertEqual(d["offline"], expected)
            self.assertEqual(d["lostPrefix"], "试验")
        self.assertEqual(trace.deadline("试验", "shiyan", candidate[:5] + [""]), "insufficient")


class PairedScoring(unittest.TestCase):
    def test_resampling_by_sentence_and_class(self):
        pairs = []
        for text, family, hits in [("甲", "mixed", (True, False)), ("甲", "edge", (False,)),
                                   ("乙", "mixed", (True,))]:
            for hit in hits:
                case = dict(goal=text, family=family, scope="same")
                pairs.append((case, attempt("错"), attempt(text if hit else "错")))
        result = report.accuracy(pairs, "text", 200)
        self.assertEqual(result["hits"], [0, 2])
        self.assertEqual(result["rates_pct"], [0, 62.5])
        self.assertEqual(result["ci95_pp"], [25, 100])

    def test_missing_row_blank_answer_and_different_letters(self):
        cases_in = [dict(typed="ab")] * 3
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.tsv"
            line = "甲\t1,2\ta\t甲\t2\t\tfalse\t3\tfalse\t7\t3\tab\n"
            path.write_text(line + "\t1\tbb\t \t2\t\tfalse\t3\tfalse\t8\t1\tab\n")
            obs = report.load_attempts(path, cases_in)
            self.assertTrue(obs[0].failed)
            self.assertEqual(obs[0].keys, [1, math.inf])
            self.assertEqual(obs[0].pick, math.inf)
            self.assertTrue(obs[1].missing)
            self.assertFalse(obs[2].missing)
            self.assertEqual(obs[2].text, "甲")
            for bad in [line + line, line.replace("ab", "ac"), line.split("\t3\tab")[0],
                        line.rstrip("\n") + "\tmain\n", line.replace("\t\t", "\t甲|乙\t"),
                        line.replace("甲", "乙", 1)]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    report.load_attempts(path, cases_in)
        case = dict(goal="甲", clean="a", scope="clean", family="clean")
        pairs = [(case, obs[2], obs[i]) for i in range(3)]
        result = report.summarize(pairs, set(), 100)
        self.assertEqual(result["absent"], [0, 1])
        self.assertEqual(result["blank"], [0, 1])
        self.assertEqual(result["immediate"]["hits"], [3, 1])
        self.assertEqual(result["speed"], "fail")

    def test_changed_word_requires_shared_clean_and_aligned_text(self):
        case = dict(goal="甲乙丙", clean="a", scope="same", family="edge", protected="0:1,2:3")
        pairs = [(case, attempt("甲乙丙", "b"), attempt("甲乙丁", "a"))]
        out = report.summarize(pairs, {"甲乙丙"}, 100)
        self.assertEqual(out["letters_only"], [0, 1])
        self.assertEqual(out["immediate"]["hits"], [1, 0])
        self.assertEqual(out["protected"]["changed"], [0, 1])
        self.assertEqual(report.protected_changes(pairs, set())["unknown"], 2)
        pairs[0][2].text = "甲"
        self.assertEqual(report.protected_changes(pairs, {"甲乙丙"})["unknown"], 2)

    def test_nearest_rank_and_failures_at_limits(self):
        for missing in (1, 2, 5, 6):
            values = [1] * (100 - missing) + [math.inf] * missing
            stats, _ = report.quantiles([values], [])
            self.assertEqual(stats["p95_ns"], 1 if missing <= 5 else math.inf)
            self.assertEqual(stats["p99_ns"], 1 if missing <= 1 else math.inf)
        result = dict(sentences=200, absent=[0, 0], coverage=True, immediate=dict(delta_pp=-0.5))
        self.assertEqual(report.accuracy_gate("clean", result), "ok")
        result["immediate"]["delta_pp"] = -0.5001
        self.assertEqual(report.accuracy_gate("clean", result), "fail")
        result["immediate"].update(delta_pp=15, ci95_pp=[0, 25])
        self.assertEqual(report.accuracy_gate("all2", result), "fail")
        result["immediate"]["ci95_pp"][0] = 0.01
        self.assertEqual(report.accuracy_gate("all2", result), "ok")
        result["coverage"] = report.coverage("same3", [(dict(scope="same", family="edge"), 0, 0)])
        self.assertEqual(report.accuracy_gate("same3", result), "retest")
        case = dict(goal="甲", clean="pin", scope="clean", family="clean")
        pairs = [(case, attempt("甲"), attempt("甲")) for _ in range(99)]
        missed = attempt("")
        missed.pick = math.inf
        result = report.summarize(pairs + [(case, attempt("甲"), missed)], set(), 20)
        self.assertEqual(result["latency"]["pick"]["delta_p95_ns"], 0)
        self.assertEqual(result["failure_pct"], [0, 1])
        self.assertEqual(result["speed"], "fail")

    def test_bootstrap_quantiles_match_expansion(self):
        groups = [[1, 1, 6], [1, 2], [7, 9, 9, 9, 10, 99] * 4, [5, math.inf]]
        draws = report.weights(len(groups), 100)
        _, samples = report.quantiles(groups, draws)
        expected = [report.nearest(sorted(v for values, copies in zip(groups, draw)
                                          for v in values * copies), 95) for draw in draws]
        self.assertEqual(samples, expected)


if __name__ == "__main__":
    unittest.main()
