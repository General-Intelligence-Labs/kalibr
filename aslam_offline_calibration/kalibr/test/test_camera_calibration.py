"""Run under the sourced Kalibr ROS environment with python3 -m unittest."""
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import aslam_cv
import aslam_cv_backend
import kalibr_camera_calibration
import kalibr_common
import numpy
import sm


calibration = importlib.import_module('kalibr_camera_calibration.CameraCalibrator')


class PoseInitialization(unittest.TestCase):
    def setUp(self):
        target = SimpleNamespace(
            getTargetType=lambda: 'aprilgrid',
            getTargetParams=lambda: dict(
                tagRows=6, tagCols=6, tagSize=.0352, tagSpacing=.3,
                subpixWindowHalfSize=5))
        self.target = target
        self.camera = self.make_camera()
        self.grid = self.camera.ctarget.grid

    def make_camera(self):
        model = kalibr_common.AslamCamera(
            'pinhole', [667, 667, 959.5, 599.5], 'equidistant',
            [0., 0., 0., 0.], [1920, 1200])
        return calibration.CameraGeometry(
            aslam_cv_backend.EquidistantPinhole, self.target,
            SimpleNamespace(topic='/cam1'), geometry=model.geometry)

    def observation(self, points):
        obs = aslam_cv.GridCalibrationTargetObservation(self.grid)
        obs.setTime(aslam_cv.Time(1, 0))
        for index, point in enumerate(points):
            obs.updateImagePoint(index, numpy.array(point, dtype=float))
        return obs

    def edge(self):
        # Six refined corners, two beyond the usable 80-degree rays.
        return self.observation([
            (1899, 279), (1886, 370), (1566, 873),
            (1476, 985), (1459, 954), (1399, 850)])

    def board(self, x, count=36, tilt=0.):
        projection = self.camera.geometry.projection()
        offset = numpy.array([x, -.08, .55])
        c, s = numpy.cos(tilt), numpy.sin(tilt)
        rotation = numpy.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        return self.observation(
            projection.euclideanToKeypoint(
                rotation @ self.grid.point(i) + offset)
            for i in range(count))

    def graph(self, observations):
        db = kalibr_camera_calibration.ObservationDatabase()
        for index, obs in enumerate(observations):
            db.addObservation(index, obs)
        return kalibr_camera_calibration.MulticamCalibrationGraph(db)

    def test_rejects_failed_pose(self):
        obs = self.edge()
        ok, pose = self.camera.geometry.estimateTransformation(obs)
        self.assertFalse(ok)
        numpy.testing.assert_array_equal(pose.T(), numpy.eye(4))
        graph = self.graph([obs])
        self.assertIsNone(graph.getTargetPoseGuess(1., [self.camera]))

    def test_valid_camera_supplies_pose(self):
        edge = self.edge()
        usable = self.observation([(i, i) for i in range(6)])
        cameras = [self.camera] * 2
        graph = self.graph([edge, usable])
        matrix = numpy.eye(4)
        matrix[2, 3] = -.5
        valid = sm.Transformation(matrix)
        offset = numpy.eye(4)
        offset[0, 3] = .064
        baseline = sm.Transformation(offset)
        cameras[1] = self.make_camera()
        cameras[1].geometry = SimpleNamespace(
            estimateTransformation=lambda obs: (True, valid))
        pose = graph.getTargetPoseGuess(1., cameras, [baseline])
        numpy.testing.assert_allclose(pose.T(), matrix @ offset)

    def test_no_joint_pose(self):
        edge = self.edge()
        with self.assertRaisesRegex(RuntimeError, 'baseline'):
            kalibr_camera_calibration.stereoCalibrate(
                self.camera, self.make_camera(), [(edge, edge)])

    def test_disjoint_poses_cannot_seed_baseline(self):
        a, b = self.board(-.1), self.board(-.164)
        with self.assertRaisesRegex(RuntimeError, 'shared'):
            kalibr_camera_calibration.stereoCalibrate(
                self.camera, self.make_camera(),
                [(a, self.edge()), (self.edge(), b)])

    def test_stereo_uses_other_eye_after_rejection(self):
        # A five-corner view cannot independently seed a pose. Its
        # observations are still consistent with the other camera.
        pairs = [(self.edge(), self.edge()),
                 (self.board(-.1), self.board(-.164)),
                 (self.board(-.2, 5), self.board(-.264)),
                 (self.board(.05), self.board(-.014, 5))]
        ok, baseline = kalibr_camera_calibration.stereoCalibrate(
            self.camera, self.make_camera(), pairs)
        self.assertTrue(ok)
        expected = numpy.eye(4)
        expected[0, 3] = -.064
        numpy.testing.assert_allclose(baseline.T(), expected, atol=1e-5)

    def test_failed_pair_restores_both_lenses(self):
        cameras = self.camera, self.make_camera()
        for cam in cameras:
            cam.fixedIntrinsics = False
        pairs = [(self.board(-.1), self.board(-.164))]
        matrix = numpy.eye(4)
        matrix[0, 3] = -.063
        seed = sm.Transformation(matrix)
        initial = [
            cam.geometry.getParameters(True, True, False)
            for cam in cameras]

        def fit():
            for cam, params in zip(cameras, initial):
                updated = params.copy()
                updated[0] += 5.
                updated[2] += 3.
                updated[-1] += .01
                if cam is cameras[1]:
                    updated[axis] = focal
                cam.geometry.setParameters(updated, True, True, False)
            if failure == 'exception':
                raise RuntimeError('pair solve failed')
            return SimpleNamespace(
                linearSolverFailure=failure == 'linear')

        for axis, focal, failure in [
                (0, -14., ''), (1, 0., ''), (1, numpy.nan, ''),
                (0, 672., 'linear'), (0, 672., 'exception'),
                (0, 672., 'baseline')]:
            with self.subTest(axis=axis, focal=focal, failure=failure):
                candidate = matrix.copy()
                candidate[0, 3] = numpy.nan if failure == 'baseline' else -.064
                with patch('aslam_backend.Optimizer2') as optimizer, patch(
                        'aslam_backend.TransformationBasicDv.'
                        'toTransformationMatrix', return_value=candidate):
                    optimizer.return_value.optimize.side_effect = fit
                    ok, baseline = kalibr_camera_calibration.stereoCalibrate(
                        *cameras, pairs, True, seed)
                self.assertFalse(ok)
                numpy.testing.assert_array_equal(baseline.T(), seed.T())
                for cam, params in zip(cameras, initial):
                    numpy.testing.assert_array_equal(
                        cam.geometry.getParameters(True, True, False),
                        params)

    def test_pair_keeps_valid_omni_refinement(self):
        model = kalibr_common.AslamCamera(
            'omni', [0., 667., 667., 959.5, 599.5], 'none', [],
            [1920, 1200])
        camera = calibration.CameraGeometry(
            aslam_cv_backend.Omni, self.target,
            SimpleNamespace(topic='/cam0'), geometry=model.geometry)
        camera.fixedIntrinsics = False
        pairs = [(self.board(-.1), self.board(-.164))]
        seed = sm.Transformation()
        candidate = numpy.eye(4)
        candidate[0, 3] = -.064

        def fit():
            params = camera.geometry.getParameters(True, True, False)
            params[1] = focal
            camera.geometry.setParameters(params, True, True, False)
            return SimpleNamespace(linearSolverFailure=False)

        for focal in (671., -14.):
            with patch('aslam_backend.Optimizer2') as optimizer, patch(
                    'aslam_backend.TransformationBasicDv.'
                    'toTransformationMatrix', return_value=candidate):
                optimizer.return_value.optimize.side_effect = fit
                ok, baseline = kalibr_camera_calibration.stereoCalibrate(
                    camera, self.camera, pairs, baseline=seed)
            self.assertEqual(ok, focal > 0)
            numpy.testing.assert_allclose(
                baseline.T(), candidate if ok else seed.T())
            self.assertEqual(camera.geometry.projection().fu(), 671.)

    def test_batch_without_any_pose(self):
        graph = self.graph([self.edge()])
        with self.assertRaisesRegex(RuntimeError, 'No usable'):
            kalibr_camera_calibration.solveFullBatch(
                [self.camera], [], graph)

    def test_fixed_overlap_and_invalid_last_view(self):
        a, b = self.board(-.1), self.board(-.164)
        graph = self.graph([a, b])
        bad = self.edge()
        bad.setTime(aslam_cv.Time(2, 0))
        db = graph.obs_db
        db.addObservation(1, bad)
        timestamps = [2., 1.]
        db.startWithOverlap(timestamps)
        self.assertEqual(timestamps, [1., 2.])
        cameras = [self.camera, self.make_camera()]
        for camera, obs in zip(cameras, (a, b)):
            camera.initialize([obs])
        offset = numpy.eye(4)
        offset[0, 3] = -.064
        fit = calibration.CameraCalibration(
            cameras, [sm.Transformation(offset)])
        with patch.object(fit, 'addTargetView', return_value=True) as add:
            self.assertTrue(fit.addGraphView(graph, timestamps[0], True))
            self.assertFalse(fit.addGraphView(graph, timestamps[1], True))
            add.assert_called_once()
            stamp, observations, pose = add.call_args.args
            self.assertEqual(stamp, 1.)
            self.assertEqual(observations, [(0, a), (1, b)])
            numpy.testing.assert_allclose(
                pose.t().flatten(), [.1, .08, -.55], atol=1e-5)

    def test_nonfinite_pose_is_not_an_initial_guess(self):
        matrix = numpy.eye(4)
        matrix[0, 3] = numpy.nan
        pose = SimpleNamespace(T=lambda: matrix)
        self.camera.geometry = SimpleNamespace(
            estimateTransformation=lambda obs: (True, pose))
        self.assertIsNone(self.camera.targetPose(self.edge()))

    def test_fixed_seed_starts_with_usable_overlap(self):
        db = kalibr_camera_calibration.ObservationDatabase()
        cameras = [self.camera, self.make_camera()]
        db.addObservation(0, self.board(-.1))
        for index, camera in enumerate(cameras):
            good = self.board(-.1 - .064 * index, 24)
            good.setTime(aslam_cv.Time(2, 0))
            camera.initialize([good])
            db.addObservation(index, good)
            bad = self.observation((1890, y) for y in range(100, 130))
            bad.setTime(aslam_cv.Time(3, 0))
            db.addObservation(index, bad)
            self.assertIsNone(camera.targetPose(bad))
        graph = kalibr_camera_calibration.MulticamCalibrationGraph(db)
        offset = numpy.eye(4)
        offset[0, 3] = -.063
        baselines = [sm.Transformation(offset)]
        fit = calibration.CameraCalibration(cameras, baselines)
        fit.optimizerOptions.nThreads = 1
        fit.optimizerOptions.maxIterations = 50
        stamps = db.getAllViewTimestamps()
        db.startWithOverlap(stamps, lambda t:
            graph.getTargetPoseGuess(t, cameras, baselines) is not None)
        self.assertEqual(stamps, [2., 1., 3.])
        for stamp in stamps:
            fit.addGraphView(graph, stamp, True)
            if fit.views:
                self.assertEqual(fit.views[0].timestamp, 2.)
        self.assertEqual(set(fit.views[0].rerrs), {0, 1})
        self.assertAlmostEqual(fit.baselines[0].T()[0, 3], -.064, places=4)

    def test_no_usable_monocular_pose(self):
        self.assertFalse(kalibr_camera_calibration.calibrateIntrinsics(
            self.camera, [self.edge()]))

    def test_bad_pose_does_not_change_free_lens_fit(self):
        views = [self.board(x, 144, tilt) for x, tilt in
                 [(-.25, -.4), (-.05, .3), (.1, .5), (-.4, .2)]]

        def solve(observations):
            camera = self.make_camera()
            camera.fixedIntrinsics = False
            self.assertTrue(kalibr_camera_calibration.calibrateIntrinsics(
                camera, observations))
            lens = camera.geometry.projection()
            return numpy.concatenate((
                lens.getParameters().flatten(),
                lens.distortion().getParameters().flatten()))

        clean = solve(views)
        mixed = solve(views[:2] + [self.edge()] + views[2:])
        self.assertTrue(numpy.isfinite(mixed).all())
        numpy.testing.assert_allclose(mixed, clean, atol=1e-6)

    def test_rejects_nonfinite_lens_or_baseline(self):
        check = kalibr_camera_calibration.checkCalibration
        bad = numpy.array([numpy.inf])
        for p, d in ((bad, [0.]), ([665.], bad)):
            distortion = SimpleNamespace(getParameters=lambda: d)
            projection = SimpleNamespace(
                getParameters=lambda: p, distortion=lambda: distortion)
            self.camera.geometry = SimpleNamespace(
                projection=lambda: projection)
            with self.assertRaisesRegex(RuntimeError, 'intrinsics'):
                check([self.camera], [])
        with self.assertRaisesRegex(RuntimeError, 'baseline'):
            check([self.make_camera()], [SimpleNamespace(T=lambda: bad)])

    def test_multicam_prefers_most_usable_corners(self):
        for count in [4, 6]:
            with self.subTest(count=count):
                observations = [self.board(-.1, 12)] * count
                observations[-1] = self.board(-.164)
                observations[0] = self.board(-.2, 48)
                cameras = [self.make_camera() for _ in observations]
                cameras[0].geometry = SimpleNamespace(
                    estimateTransformation=lambda obs: (False, None))
                shift, turn = numpy.eye(4), numpy.eye(4)
                shift[0, 3] = -.064
                turn[:2, :2] = [[0., -1.], [1., 0.]]
                chain = [sm.Transformation()] * (count - 3)
                chain.extend([sm.Transformation(shift),
                              sm.Transformation(turn)])
                pose = self.graph(observations).getTargetPoseGuess(
                    1., cameras, chain)
                numpy.testing.assert_allclose(
                    pose.t().flatten(), [.164, .016, -.55], atol=1e-5)

    def test_final_fit_requires_finite_parameters(self):
        fit = calibration.CameraCalibration([self.camera], [])
        with self.assertRaises(calibration.OptimizationDiverged):
            fit.finalize()
        fit.views = [object()]
        result = SimpleNamespace(
            JStart=1., JFinal=1., numIterations=0, elapsedTime=.1,
            rankTheta=0, rankThetaDeficiency=0)
        fit.estimator = SimpleNamespace(reoptimize=lambda: result)
        fit.finalize()  # Fixed monocular poses can already be optimal.
        fit.poseOnly = False
        with self.assertRaises(calibration.OptimizationDiverged):
            fit.finalize()
        result.numIterations = 1
        fit.baselines = [SimpleNamespace(T=lambda: [numpy.nan])]
        with self.assertRaisesRegex(RuntimeError, 'baseline'):
            fit.finalize()
        fit.views = []
        with self.assertRaisesRegex(RuntimeError, 'No usable'):
            fit.finalize()


class RejectedViewLifecycle(unittest.TestCase):
    def make_calibrator(self, batches=2, accepted=False, iterations=50,
                        batches_after=None):
        calibrator = object.__new__(calibration.CameraCalibration)
        calibrator.poseOnly = False
        calibrator.cameras = []
        calibrator.target = object()
        calibrator.baselines = []
        calibrator.useBlakeZissermanMest = False
        calibrator.optimizerOptions = SimpleNamespace(maxIterations=50)
        calibrator.views = [object() for _ in range(batches)]
        result = SimpleNamespace(numIterations=iterations, batchAccepted=accepted)
        counts = iter([batches, batches if batches_after is None else batches_after])
        calibrator.estimator = SimpleNamespace(
            getNumBatches=lambda: next(counts),
            addBatch=lambda problem, force: result)
        return calibrator

    def add_view(self, calibrator, force=False):
        problem = object()
        with patch.object(calibration.CalibrationTargetOptimizationProblem,
                          'fromTargetViewObservations', return_value=problem):
            return calibrator.addTargetView(123.0, [], None, force), problem

    def test_rejected_failed_view_preserves_fit_and_next_good_view_can_be_added(self):
        calibrator = self.make_calibrator()
        previous = list(calibrator.views)
        success, _ = self.add_view(calibrator)
        self.assertFalse(success)
        self.assertEqual(calibrator.views, previous)
        calibrator.estimator = SimpleNamespace(
            getNumBatches=lambda: len(previous),
            addBatch=lambda problem, force: SimpleNamespace(
                numIterations=3, batchAccepted=True))
        success, problem = self.add_view(calibrator)
        self.assertTrue(success)
        self.assertEqual(calibrator.views, previous + [problem])

    def test_unsafe_nonconvergence_still_restarts(self):
        scenarios = [dict(batches=0), dict(accepted=True),
                     dict(batches_after=3), dict(force=True)]
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                options = dict(scenario)
                force = options.pop('force', False)
                calibrator = self.make_calibrator(**options)
                previous = list(calibrator.views)
                with self.assertRaises(calibration.OptimizationDiverged):
                    self.add_view(calibrator, force)
                self.assertEqual(calibrator.views, previous)

    def test_convergent_information_rejection_does_not_add_a_view(self):
        calibrator = self.make_calibrator(iterations=3)
        previous = list(calibrator.views)
        success, _ = self.add_view(calibrator)
        self.assertFalse(success)
        self.assertEqual(calibrator.views, previous)


if __name__ == '__main__':
    unittest.main()
