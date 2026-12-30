import csv
import math
from pathlib import Path
from collections import deque
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from motion import BallMotion, FrameClock, flight_state


class MotionTests(unittest.TestCase):
    def test_exact_legacy_30hz_regular_motion_and_hysteresis(self):
        m=BallMotion()
        raw=deque(maxlen=4); last=None; state=False
        for i in range(250):
            p=(100+15*i+9*math.cos(i),150+10*math.sin(i))
            raw.append(p)
            old=tuple(sum(q[j] for q in raw)/len(raw) for j in (0,1))
            legacy_speed=math.dist(last,old) if last else 0
            if legacy_speed>18: state=True
            elif legacy_speed<10: state=False
            result=m.update(p,i/30)
            self.assertAlmostEqual(result.point[0],old[0],places=8)
            self.assertAlmostEqual(result.point[1],old[1],places=8)
            self.assertAlmostEqual(result.speed_px_s/30,legacy_speed,places=8)
            self.assertEqual(result.in_flight,state)
            last=old

    def test_cross_rate_constant_motion(self):
        count=0
        for fps in (15,24,25,29.97,30,48,60,90,120):
            for vx in (-720,-541,-540,-539,-301,-300,-299,0,299,300,301,539,540,541,720):
                for vy in (0, -180, 180):
                    m=BallMotion()
                    for i in range(int(fps*.6)+1):
                        t=i/fps
                        sample=m.update((100+vx*t,100+vy*t),t)
                        if t<.22: continue
                        # Same image velocity, even when frame displacements differ.
                        self.assertAlmostEqual(sample.speed_px_s,math.hypot(vx,vy),places=4)
                        self.assertAlmostEqual(sample.vy_px_s,vy,places=4)
                        if math.hypot(vx,vy)>540: self.assertTrue(sample.in_flight)
                        if math.hypot(vx,vy)<300: self.assertFalse(sample.in_flight)
                        count+=1
        self.assertGreater(count,1000)

    def test_variable_rate_and_timestamp_fallback(self):
        c=FrameClock(30)
        self.assertEqual(c.observe(0),(0.0,"opencv_pts"))
        self.assertEqual(c.observe(40),(.04,"opencv_pts"))
        t,src=c.observe(40)
        self.assertAlmostEqual(t,.04+1/30); self.assertEqual(src,"nominal_fps")
        self.assertEqual(c.observe(120),(.12,"opencv_pts"))
        t,src=FrameClock(float("nan")).observe(float("nan"))
        self.assertEqual((t,src),(0.0,"assumed_30fps"))
        m=BallMotion()
        t=0
        for i in range(100):
            t+= [0.015,.02,.022,.041,.017][i%5]
            r=m.update((720*t,-150*t),t)
            if t>.22:
                self.assertAlmostEqual(r.speed_px_s,math.hypot(720,150),places=4)
                self.assertTrue(r.in_flight)

    def test_prediction_horizon_and_strict_boundaries(self):
        for fps in (24,30,60,120):
            m=BallMotion()
            for i in range(fps):
                r=m.update((720*i/fps,0),i/fps)
            for i in range(1,math.ceil(fps/3)):
                self.assertTrue(m.update(None,(fps-1+i)/fps).predicted)
            r=m.update(None,(fps-1+math.ceil(fps/3))/fps)
            self.assertFalse(r.predicted)
            self.assertIsNone(r.point)
        self.assertFalse(flight_state(False,540))
        self.assertTrue(flight_state(True,300))
        self.assertTrue(flight_state(False,541))
        self.assertFalse(flight_state(True,299))

    def test_invalid_coordinate_does_not_consume_timestamp(self):
        for invalid in ((1,), (1, float("nan")), (1, "bad"), 5, (1, float("inf"))):
            with self.subTest(invalid=invalid):
                m, reference = BallMotion(), BallMotion()
                for track in (m, reference):
                    track.update((0, 0), 0)
                    track.update((10, 0), 1/30)
                with self.assertRaisesRegex(ValueError, "finite x/y"):
                    m.update(invalid, 2/30)
                self.assertEqual(m.update((20, 0), 2/30),
                                 reference.update((20, 0), 2/30))

    def test_invalid_timestamp_rejected(self):
        m=BallMotion();m.update((1,2),0)
        with self.assertRaises(ValueError): m.update((2,3),0)
        with self.assertRaises(ValueError): m.update((2,3),float("nan"))


class VideoIntegration(unittest.TestCase):
    """Real OpenCV video encode/decode, deliberately synthetic detection boxes."""
    def test_main_at_30_and_60(self):
        import cv2
        import numpy as np
        from shooter_detect import main
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            for fps in (30,60):
                n=int(.65*fps)
                src=root/f"in{fps}.mp4"; dst=root/f"out{fps}.mp4"; csvpath=root/f"rows{fps}.csv"
                writer=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*"mp4v"),fps,(640,360))
                self.assertTrue(writer.isOpened())
                try:
                    for i in range(n):
                        frame=np.zeros((360,640,3),np.uint8)
                        cv2.circle(frame,(round(40+720*i/fps),200),8,(10,120,240),-1)
                        writer.write(frame)
                finally: writer.release()
                class FixtureModel:
                    def __init__(self): self.i=0
                    def track(self,frame,**kw):
                        cx=40+720*self.i/fps
                        self.i+=1
                        b=SimpleNamespace(xyxy=np.array([[cx-8,192,cx+8,208]]),
                             cls=np.array([32]),conf=np.array([.9]),id=np.array([1]))
                        return [SimpleNamespace(boxes=b)]
                main(["--video",str(src),"--out",str(dst),"--csv",str(csvpath)],
                     model_factory=lambda _:FixtureModel())
                with csvpath.open() as f: rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),n)
                settled=[r for r in rows if float(r["timestamp_s"])>.22]
                self.assertTrue(settled)
                self.assertTrue(all(int(r["in_flight"]) for r in settled))
                self.assertTrue(all(abs(float(r["ball_speed_px_s"])-720)<1 for r in settled))
                capture=cv2.VideoCapture(str(dst))
                try:
                    count=0
                    while capture.read()[0]: count+=1
                    self.assertEqual(count,n)
                finally: capture.release()


    def test_empty_detection_csv_and_preflight(self):
        import cv2
        import numpy as np
        from shooter_detect import main
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); src=root/"clip.mp4"; dst=root/"out.mp4"; logged=root/"out.csv"
            writer=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*"mp4v"),30,(320,240))
            self.assertTrue(writer.isOpened())
            for _ in range(3): writer.write(np.zeros((240,320,3),np.uint8))
            writer.release()
            class NoDetections:
                def track(self,*a,**kw): return [SimpleNamespace(boxes=None)]
            factory=lambda _:NoDetections()
            for args in (["--out",str(src)],["--out",str(dst),"--csv",str(dst)],
                         ["--out",str(dst),"--hoop-region","1,2,3"]):
                with self.assertRaises(SystemExit):
                    main(["--video",str(src),*args],model_factory=factory)
            main(["--video",str(src),"--out",str(dst),"--csv",str(logged)],model_factory=factory)
            with logged.open() as handle:
                rows=csv.DictReader(handle)
                self.assertIn("timestamp_source",rows.fieldnames)
                self.assertEqual(list(rows),[])


if __name__=="__main__": unittest.main()
