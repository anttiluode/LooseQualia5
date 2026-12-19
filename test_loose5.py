"""python3.13 -m unittest -v test_loose5. Random tiny models on the CPU: the wiring, not the pictures."""
import json
import os
import tempfile
import unittest

import numpy as np
import torch

import check
import tiny
import words as wordlist
from loose5 import Studio
from slots import Slots


class SlotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = tiny.bridge()
        cls.sl = Slots(cls.br)

    def test_a_written_word_reads_exactly_like_the_word_in_its_slot(self):
        """'the thing lighthouse' with 'ancient' written over 'thing' after block 8: at that slot every reader
        (blocks 8, 17, 26 on the real model) sees what it sees in 'the ancient lighthouse'."""
        br = self.br
        real = br.encode('the ancient lighthouse')['words']
        pos = br.positions('the thing lighthouse', [(4, 9)])[0]
        wrote = br.encode('the thing lighthouse', writes=[(self.sl.block, pos, self.sl.states['ancient'])])['words']
        torch.testing.assert_close(wrote[pos], real[pos], rtol=1e-4, atol=1e-5)
        self.assertGreater(float((wrote[pos + 1] - real[pos + 1]).abs().max()), 0)   # the noun saw 'thing' early on

    def test_blend_ends_are_the_concepts(self):
        np.testing.assert_allclose(self.sl.blend('golden', 'moonlit', 0.0), self.sl.states['golden'], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(self.sl.blend('golden', 'moonlit', 1.0), self.sl.states['moonlit'], rtol=1e-5, atol=1e-5)
        mid = self.sl.blend('golden', 'moonlit', 0.5) - self.sl.mu
        ends = [np.linalg.norm(self.sl.states[w] - self.sl.mu) for w in ('golden', 'moonlit')]
        self.assertAlmostEqual(float(np.linalg.norm(mid)), float(np.mean(ends)), places=3)

    def test_each_slot_is_its_own_address(self):
        phrase, pos = self.sl.layout(4)
        self.assertEqual(phrase, 'the thing thing thing thing')
        self.assertEqual(len(set(pos)), 4)
        a = self.sl.words([dict(a='golden'), dict(a='ancient'), dict(a='coastal'), dict(a='lighthouse')])
        b = self.sl.words([dict(a='golden'), dict(a='ancient'), dict(a='coastal'), dict(a='windmill')])
        torch.testing.assert_close(a[:pos[3]], b[:pos[3]])      # changing the last slot leaves the earlier ones
        self.assertGreater(float((a[pos[3]] - b[pos[3]]).abs().max()), 0)

    def test_studio_paints_and_slides(self):
        with tempfile.TemporaryDirectory() as d:
            st = Studio(self.sl, d, 64)
            r = st.paint(dict(slots=[dict(role='light', a='golden'), dict(role='thing', a='a red lighthouse')]))
            self.assertTrue(r['img'].startswith('data:image/jpeg'))
            r = st.slide(dict(slots=[dict(role='place', a='coastal', b='underwater'), dict(role='thing', a='owl')],
                              role='place', frames=4))
            self.assertEqual(sum(r['painted']), 4)
            self.assertEqual(len(r['frames']), 4 + sum(1 for p in r['painted'] if not p))
            self.assertIn('underwater', r['labels'][-1])
            runs = os.listdir(d)
            self.assertTrue(os.path.exists(os.path.join(d, runs[0], 'slide.gif')))
            info = json.load(open(os.path.join(d, runs[0], 'slide.json')))
            for k in ('concept_distance', 'picture_change', 'picture_path', 'in_between'):
                self.assertIn(k, info)


class BankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = tiny.bridge()
        cls.sl = Slots(cls.br)
        cls.words = sorted({w for p in __import__('slots').PALETTE.values() for w in p} | {f'word{i}' for i in range(120)})
        cls.sl.load_bank(cls.words, batch=7, log=lambda m: None)

    def test_batched_reading_stops_at_block_8_and_matches_one_at_a_time(self):
        for w in ('golden', 'word17', 'lighthouse'):
            one = self.br.encode(f'the {w}', capture=[self.sl.block])['cap'][self.sl.block]
            np.testing.assert_allclose(self.sl.bank[self.sl.index[w]].astype(np.float32), one, rtol=2e-3, atol=2e-3)
        self.assertEqual(self.sl.bank.dtype, np.float16)

    def test_the_ring_goes_from_near_to_anywhere(self):
        lo, hi = Slots.ring(0)
        self.assertLess(hi, 0.02)
        lo, hi = Slots.ring(0.35)
        self.assertTrue(0.05 < lo < hi < 0.4)
        self.assertEqual(Slots.ring(1), (0.0, 1.0) if Slots.ring(1)[0] == 0 else Slots.ring(1))
        self.assertGreater(Slots.ring(1)[1] - Slots.ring(1)[0], 0.99)

    def test_close_picks_are_near_and_far_picks_are_far(self):
        rng = np.random.default_rng(0)
        near = [self.sl.pick('golden', 0.0, rng=rng)['rank'] for _ in range(10)]
        far = [self.sl.pick('golden', 1.0, rng=rng)['rank'] for _ in range(40)]
        self.assertLess(max(near), 0.05)
        self.assertGreater(np.mean(far), 0.25)
        self.assertNotEqual(self.sl.pick('golden', 0.0, rng=rng)['word'], 'golden')

    def test_in_betweens_sit_between_painted_frames(self):
        from slots import fill
        got = self.sl.paint_many([[dict(a='golden'), dict(a='owl')], [dict(a='stormy'), dict(a='owl')]], 64, 1,
                                 latent=True)
        imgs, lats = [g[0] for g in got], [g[1] for g in got]
        ts, out, painted = fill(self.sl, [0.0, 1.0], imgs, lats, 3)
        self.assertEqual(painted[0] and painted[-1], True)
        self.assertEqual(len(out), len(ts))
        self.assertEqual(ts, sorted(ts))
        same = self.sl.between(lats[0], lats[0], 1)[0]
        self.assertLess(np.abs(np.asarray(same, float) - np.asarray(imgs[0], float)).mean(), 2.0)


class HarvestTest(unittest.TestCase):
    def test_harvest_keeps_whole_lower_case_words_and_drops_the_rest(self):
        cand = ['lighthouse', 'Paris', 'plants', 'plant', 'televis', 'nudity', 'cat', 'walking', 'walk', 'meadow']
        got = wordlist.harvest(cand, wordlist.Fence(), english=lambda w: w != 'televis', profane=lambda w: False)
        self.assertEqual(got, ['lighthouse', 'plant', 'walk', 'meadow'])


class EvenSlideTest(unittest.TestCase):
    def test_frames_crowd_into_the_burst(self):
        """A fake painter whose picture jumps around t = 0.55 (like golden -> stormy): even spacing puts the frames
        there and leaves the flat ends sparse, so no single step carries most of the change."""
        from PIL import Image
        from slots import change, even_slide

        class Fake:
            def paint_many(self, frames, size, seed, latent=False):
                ims = [Image.new('RGB', (32, 32), (int(255 / (1 + np.exp(-30 * (f - 0.55)))),) * 3) for f in frames]
                return [(im, None) for im in ims] if latent else ims
        uni = [i / 11 for i in range(12)]
        ims = Fake().paint_many(uni, 32, 0)
        u = [change(a, b) for a, b in zip(ims, ims[1:])]
        ts, imgs, steps, _ = even_slide(Fake(), lambda t: t, 12, 32, 0)
        self.assertEqual(len(imgs), 12)
        self.assertEqual(ts, sorted(ts))
        self.assertLess(max(steps) / sum(steps), 0.6 * max(u) / sum(u))
        inside = sum(0.4 <= t <= 0.7 for t in ts)
        self.assertGreater(inside, sum(0.4 <= t <= 0.7 for t in uni))


class CheckTest(unittest.TestCase):
    def test_check_runs_and_copying_every_row_back_gives_the_words(self):
        with tempfile.TemporaryDirectory() as d:
            out = check.main(['--tiny', '--out', d])
            for name in ('check.html', 'report.txt', 'results.json'):
                self.assertTrue(os.path.exists(os.path.join(out, name)))
        br = tiny.bridge()
        b0, w = br.encode('the thing piano')['words'], br.encode('the golden piano')['words']
        allrows = check.mix_rows(b0, w, range(w.shape[0]), (0, 1, 2), br.hidden)
        torch.testing.assert_close(allrows, w)


if __name__ == '__main__':
    unittest.main()
