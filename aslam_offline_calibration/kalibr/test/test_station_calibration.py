"""Native binding checks, run in the sourced ROS/Kalibr environment."""
import importlib
import pathlib
import pickle
import runpy
import tempfile
import unittest
from types import SimpleNamespace

import aslam_cameras_april as april
import kalibr_common as kc
from kalibr_imu_camera_calibration.reference_track import select_interval

calibration = importlib.import_module('kalibr_camera_calibration.CameraCalibrator')


class StationCalibration(unittest.TestCase):
    def test_imu_pinhole_pose_filter_before_track_selection(self):
        import numpy as np
        from kalibr_imu_camera_calibration.IccSensors import IccCamera

        # In target coordinates the camera looks along +x from (-1, 0, -1).
        pose = np.array([[0., 0., 1., -1.], [0., 1., 0., 0.],
                         [-1., 0., 0., -1.], [0., 0., 0., 1.]])

        def view(median=0.5, count=6):
            points = np.array([[0.1 * (i % 2), 0.1 * (i // 2), 0.] for i in range(count)]
                              + [[-1.01, 0., 0.], [-0.99, 1., 0.], [0., 1., 0.]])
            errors = np.zeros((len(points), 2))
            errors[:, 0] = median
            errors[-1, 0] = 6.
            removed = []
            return SimpleNamespace(
                getCornersIdx=lambda: np.arange(len(points)) * 2,
                T_t_c=lambda: SimpleNamespace(T=lambda: pose),
                getCornersTargetFrame=lambda: points,
                getCornersImageFrame=lambda: np.zeros_like(errors),
                getCornerReprojection=lambda geometry: errors,
                removeImagePoint=removed.append, removed=removed)

        good = [view() for _ in range(3)]
        camera = SimpleNamespace(
            dataset=SimpleNamespace(topic='/cam0/image_raw'),
            camConfig=SimpleNamespace(getIntrinsics=lambda: ('pinhole', []),
                                      getDistortion=lambda: ('equidistant', [])),
            targetConfig=SimpleNamespace(getTargetType=lambda: 'aprilgrid'),
            camera=SimpleNamespace(geometry=object()),
            targetObservations=good + [view(14.), view(np.nan), view(count=5)])
        IccCamera.filterPinholePoses(camera)
        self.assertEqual(camera.targetObservations, good)
        for observation in good:
            self.assertEqual(observation.removed, [12, 14, 16])
        camera.targetObservations = [view(), view(), view(4.)]
        with self.assertRaisesRegex(ValueError, 'Too few'):
            IccCamera.filterPinholePoses(camera)
        camera.camConfig.getIntrinsics = lambda: ('omni', [])
        with self.assertRaisesRegex(ValueError, 'pinhole-equi'):
            IccCamera.filterPinholePoses(camera)

    def test_stereo_starts_with_shared_corners(self):
        from kalibr_camera_calibration.ObsDb import ObservationDatabase
        db = ObservationDatabase()
        for stamp, corners in enumerate([
                [range(90)], [range(40), range(40, 80)],
                [range(10), range(4, 10)], [range(20), range(6, 20)]], 1):
            db.targetViews[stamp] = {
                cam: {'observed_corners': set(ids)}
                for cam, ids in enumerate(corners)
            }
        stamps = [1, 3, 2, 4]
        db.startWithOverlap(stamps)
        self.assertEqual(stamps, [4, 1, 3, 2])
        stamps = [1, 2]
        db.startWithOverlap(stamps)
        self.assertEqual(stamps, [1, 2])

    def test_interior_fit_uses_image_center_and_real_corner_ids(self):
        import numpy as np
        script = pathlib.Path(__file__).parents[1] / 'python/kalibr_calibrate_cameras'
        trim = runpy.run_path(str(script), run_name='camera_cli')['interiorObservations']

        def view(count):
            points = {2*i: [960., 600.] for i in range(count)}
            points[0] = [59.5, 599.5]  # exactly on the radius
            points[3] = [1859.6, 599.5]
            return SimpleNamespace(
                imCols=lambda: 1920, imRows=lambda: 1200,
                getCornersIdx=lambda: list(points),
                getCornersImageFrame=lambda: np.array(list(points.values())),
                removeImagePoint=points.pop)

        supported, sparse = view(12), view(11)
        self.assertEqual(trim([supported, sparse], 900, 'cam0'), [supported])
        self.assertEqual(supported.getCornersIdx(), list(range(0, 24, 2)))
        with self.assertRaisesRegex(RuntimeError, 'cam1'):
            trim([sparse], 900, 'cam1')

    def test_corner_radius_is_opt_in_and_only_for_free_equidistant_lenses(self):
        import sys
        from unittest.mock import patch
        script = pathlib.Path(__file__).parents[1] / 'python/kalibr_calibrate_cameras'
        parse = runpy.run_path(str(script), run_name='camera_cli')['parseArgs']
        args = [str(script), '--topics', '/cam0', '--target', 'target.yaml',
                '--models', 'pinhole-equi']
        with patch.object(sys, 'argv', args):
            self.assertIsNone(parse().max_corner_radius)
        for radius, extra in [('0', []), ('nan', []), ('inf', []),
                              ('900', ['--fixed-intrinsics', 'lenses.yaml']),
                              ('900', ['--models', 'pinhole-radtan'])]:
            with patch.object(sys, 'argv', args + ['--max-corner-radius', radius] + extra):
                with self.assertRaises(SystemExit):
                    parse()

    def test_observation_rejected_when_refinement_removes_pose_correspondences(self):
        import cv2
        import numpy as np
        import aslam_cv as acv
        dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
        image = np.full((240, 240), 255, dtype=np.uint8)
        for index in range(4):
            x, y = 30 + (index % 2)*100, 30 + (index // 2)*100
            image[y:y+80, x:x+80] = cv2.aruco.drawMarker(dictionary, index, 80, borderBits=2)
        camera = kc.AslamCamera('pinhole', [300, 300, 120, 120],
                                'radtan', [0, 0, 0, 0], [240, 240])
        def detector(displacement):
            options = april.AprilgridOptions()
            options.maxSubpixDisplacement2 = displacement
            grid = april.GridCalibrationTargetAprilgrid(2, 2, .0352, .3, options)
            return acv.GridDetector(camera.geometry, grid, acv.GridDetectorOptions())
        found, observation = detector(1.5).findTargetNoTransformation(acv.Time(0, 0), image.copy())
        self.assertTrue(found)
        self.assertGreaterEqual(len(observation.getCornersIdx()), april.MINIMUM_POSE_CORNERS)
        # Force every refinement candidate to be removed, independently of its
        # subpixel displacement. Raw tag detection still succeeds on this image.
        found, observation = detector(-1).findTargetNoTransformation(acv.Time(0, 0), image.copy())
        self.assertFalse(found)
        self.assertFalse(detector(-1).findTarget(acv.Time(0, 0), image.copy())[0])

    def test_window_default_and_serialization(self):
        options = april.AprilgridOptions()
        self.assertEqual(options.subpixWindowHalfSize, 2)
        options.subpixWindowHalfSize = 5
        self.assertEqual(pickle.loads(pickle.dumps(options)).subpixWindowHalfSize, 5)

    def test_pose_initializer_rejects_too_few_usable_backprojections(self):
        import numpy as np
        import aslam_cv as acv
        grid = april.GridCalibrationTargetAprilgrid(3, 3, .0352, .3)
        camera = kc.AslamCamera('pinhole', [300, 300, 120, 120],
                                'radtan', [0, 0, 0, 0], [240, 240])
        for count in (4, 5):
            observation = acv.GridCalibrationTargetObservation(grid)
            for index in range(count):
                observation.updateImagePoint(index, np.array([60.+index*12, 100.]))
            # Correspondences are collinear, so iterative PnP would enter its
            # six-point DLT initializer instead of a planar homography.
            self.assertFalse(camera.geometry.estimateTransformation(observation)[0])

    def test_reference_track_guard_enabled_for_legacy_cli(self):
        import runpy
        import sys
        from unittest.mock import patch
        script = pathlib.Path(__file__).parents[1] / 'python/kalibr_calibrate_imu_camera'
        parse = runpy.run_path(str(script), run_name='kalibr_imu_cli')['parseArgs']
        args = [str(script), '--bag', '/tmp/test.bag', '--cams', '/tmp/cams.yaml',
                '--imu', '/tmp/imu.yaml', '--target', '/tmp/target.yaml']
        with patch.object(sys, 'argv', args):
            self.assertEqual(parse().max_reference_gap, 2.)
            self.assertFalse(parse().reference_camera_fallback)
        with patch.object(sys, 'argv', args + ['--max-reference-gap', '0']):
            self.assertEqual(parse().max_reference_gap, 0.)
        with patch.object(sys, 'argv', args + ['--reference-camera-fallback']):
            self.assertTrue(parse().reference_camera_fallback)
        with patch.object(sys, 'argv', args + ['--max-reference-gap', '0',
                                              '--reference-camera-fallback']):
            with self.assertRaises(SystemExit) as error:
                parse()
            self.assertEqual(error.exception.code, 2)

    def test_target_window_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'target.yaml'
            body = 'target_type: aprilgrid\ntagRows: 6\ntagCols: 6\ntagSize: 0.0352\ntagSpacing: 0.3\n'
            path.write_text(body)
            self.assertEqual(kc.CalibrationTargetParameters(str(path)).getTargetParams()['subpixWindowHalfSize'], 2)
            camera_target = kc.CalibrationTargetParameters(str(path), defaultSubpixWindowHalfSize=5)
            self.assertEqual(camera_target.getTargetParams()['subpixWindowHalfSize'], 5)
            path.write_text(body + 'subpixWindowHalfSize: 3\n')
            explicit = kc.CalibrationTargetParameters(str(path), defaultSubpixWindowHalfSize=5)
            self.assertEqual(explicit.getTargetParams()['subpixWindowHalfSize'], 3)
            path.write_text(body + 'subpixWindowHalfSize: 5\n')
            self.assertEqual(kc.CalibrationTargetParameters(str(path)).getTargetParams()['subpixWindowHalfSize'], 5)
            for invalid in ['0', '-1', '11', '2.5', 'true']:
                path.write_text(body + 'subpixWindowHalfSize: ' + invalid + '\n')
                with self.assertRaises(RuntimeError):
                    kc.CalibrationTargetParameters(str(path)).getTargetParams()

    def test_fixed_lens_retry_seeds_but_does_not_reestimate_initial_baseline(self):
        import numpy as np
        script = pathlib.Path(__file__).resolve().parents[1] / "python/kalibr_calibrate_cameras"
        initial_baselines = runpy.run_path(str(script))["initialBaselines"]
        guess = object()
        graph = SimpleNamespace(getInitialGuesses=lambda cameras: [guess])
        matrix = np.eye(4)
        matrix[0, 3] = 0.063
        seed = SimpleNamespace(T=lambda: matrix)
        chain = SimpleNamespace(getExtrinsicsLastCamToHere=lambda index: seed)
        cameras = [object(), object()]
        self.assertEqual(initial_baselines(graph, cameras, None), [guess])
        self.assertEqual(initial_baselines(graph, cameras, chain), [seed])
        matrix[0, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite baseline"):
            initial_baselines(graph, cameras, chain)

    def test_fixed_lenses_cannot_be_reactivated(self):
        camera = object.__new__(calibration.CameraGeometry)
        camera.fixedIntrinsics = True
        states = []
        variable = SimpleNamespace(setActive=states.append)
        camera.dv = SimpleNamespace(projectionDesignVariable=lambda: variable,
                                    distortionDesignVariable=lambda: variable,
                                    shutterDesignVariable=lambda: variable)
        camera.setDvActiveStatus(True, True, True)
        self.assertEqual(states, [False, False, False])
        self.assertTrue(camera.initGeometryFromObservations([object()]))

    def test_longest_interval_preserves_absolute_clock(self):
        times = [1000 + i*.5 for i in range(50)] + [1040 + i*.5 for i in range(100)]
        self.assertEqual(select_interval(times, 2, 20), (1040, 1089.5))

    def test_short_or_invalid_tracks_fail(self):
        for times in [[], [1, 2, 3], [1, 1, 50], [1, float('nan'), 50]]:
            with self.assertRaises(ValueError):
                select_interval(times, 2, 20)


class SharedClockInitialization(unittest.TestCase):
    def test_reference_prior_does_not_lock_individual_camera_delays(self):
        from kalibr_imu_camera_calibration.IccCalibrator import IccCalibrator
        from kalibr_imu_camera_calibration.IccSensors import IccCamera
        import sm
        import aslam_backend as backend
        calibrator = IccCalibrator()
        calibrator.ImuList = [object()]
        cameras, correlated = [], []
        for index in range(6):
            camera = object.__new__(IccCamera)
            camera.T_extrinsic = sm.Transformation()
            def prior(imu, verbose, camera=camera, index=index):
                correlated.append(index)
                camera.timeshiftCamToImuPrior = .002
            camera.findTimeshiftCameraImuPrior = prior
            cameras.append(camera)
        class Initialized(Exception): pass
        def stop(imu): raise Initialized()
        calibrator.CameraChain = SimpleNamespace(
            camList=cameras, referenceCameraIndex=0, findOrientationPriorCameraChainToImu=stop)
        with self.assertRaises(Initialized):
            calibrator.buildProblem(sharedCameraClock=True)
        self.assertEqual(correlated, [0])
        self.assertEqual([c.timeshiftCamToImuPrior for c in cameras], [.002]*6)
        import incremental_calibration
        problem = incremental_calibration.CalibrationOptimizationProblem()
        for camera in cameras:
            camera.addDesignVariables(problem, noTimeCalibration=False)
            self.assertTrue(camera.cameraTimeToImuTimeDv.isActive())

    def test_interval_prefers_usable_all_camera_coverage(self):
        first = list(range(0, 51))
        second = list(range(60, 101))
        self.assertEqual(select_interval(first + second, 2, 20,
                         required_tracks=[[65, 75, 90]], imu_range=(0, 100)), (60, 100))

    def test_auxiliary_reference_maps_priors_back_without_changing_camera_baselines(self):
        import numpy as np
        import sm
        from kalibr_imu_camera_calibration.IccSensors import IccCameraChain

        chain = object.__new__(IccCameraChain)
        cam1_from_cam0 = np.array([[0., -1, 0, .06], [1., 0, 0, .01],
                                   [0., 0, 1, 0], [0., 0, 0, 1]])
        cam2_from_cam1 = np.array([[1., 0, 0, 0], [0., 0, -1, .03],
                                   [0., 1, 0, 0], [0., 0, 0, 1]])
        cam2_from_imu = np.array([[0., 1, 0, .01], [-1., 0, 0, .004],
                                  [0., 0, 1, .02], [0., 0, 0, 1]])
        imu = object()
        gravity = object()
        spline = object()

        def estimate(sensor, initial):
            self.assertIs(sensor, imu)
            np.testing.assert_allclose(initial.T(), np.eye(4))
            return sm.Transformation(cam2_from_imu)

        def initialize(*args, extrinsic):
            np.testing.assert_allclose(extrinsic.T(), cam2_from_imu, atol=1e-12)
            return spline

        chain.camList = [SimpleNamespace(T_extrinsic=sm.Transformation()),
                         SimpleNamespace(T_extrinsic=sm.Transformation(cam1_from_cam0)),
                         SimpleNamespace(T_extrinsic=sm.Transformation(cam2_from_cam1),
                                         findOrientationPriorCameraToImu=estimate,
                                         getEstimatedGravity=lambda: gravity,
                                         initPoseSplineFromCamera=initialize)]
        chain.referenceCameraIndex = 2
        chain.findOrientationPriorCameraChainToImu(imu)
        np.testing.assert_allclose(
            chain.camList[0].T_extrinsic.T(),
            np.linalg.inv(cam2_from_cam1 @ cam1_from_cam0) @ cam2_from_imu, atol=1e-12)
        np.testing.assert_allclose(chain.camList[1].T_extrinsic.T(), cam1_from_cam0, atol=1e-12)
        np.testing.assert_allclose(chain.camList[2].T_extrinsic.T(), cam2_from_cam1, atol=1e-12)
        self.assertIs(chain.getEstimatedGravity(), gravity)
        self.assertIs(chain.initializePoseSplineFromCameraChain(), spline)


class ExtractionObservation:
    def __init__(self, index): self.index, self.cleared = index, False
    def clearImage(self): self.cleared = True


class ExtractionDetector:
    def __init__(self, completed, fail=False): self.completed, self.fail = completed, fail
    def findTarget(self, stamp, image):
        import time
        time.sleep(.01)
        if self.fail:
            raise ValueError('detector failure')
        with self.completed.get_lock(): self.completed.value += 1
        return True, ExtractionObservation(int(stamp))


class BoundedExtraction(unittest.TestCase):
    def test_bounded_images_order_and_worker_failure(self):
        import multiprocessing
        import numpy as np
        from kalibr_common.TargetExtractor import extractCornersFromDataset
        completed = multiprocessing.Value('i', 0)
        def images():
            for index in range(20):
                if index - completed.value >= 4:
                    raise AssertionError('decoded-image backlog exceeded twice the worker count')
                yield index, np.zeros((2, 2), dtype=np.uint8)
        dataset = SimpleNamespace(numImages=lambda: 20, readDataset=images, topic='/test')
        result = extractCornersFromDataset(dataset, ExtractionDetector(completed), multithreading=True, numProcesses=2)
        self.assertEqual([obs.index for obs in result], list(range(20)))
        self.assertTrue(all(obs.cleared for obs in result))
        completed.value = 0
        with self.assertRaisesRegex(ValueError, 'detector failure'):
            extractCornersFromDataset(dataset, ExtractionDetector(completed, fail=True), multithreading=True, numProcesses=2)


class OutlierReadiness(unittest.TestCase):
    def test_short_multicam_sweep_counts_actual_views_per_camera(self):
        views = [SimpleNamespace(rerrs={camera: [object()] for camera in range(6)}) for _ in range(20)]
        self.assertEqual(calibration.camerasReadyForOutlierFiltering(views, 20), set(range(6)))
        views[-1].rerrs[5] = [None, None]
        self.assertEqual(calibration.camerasReadyForOutlierFiltering(views, 20), set(range(5)))


class FrontFacingAdmission(unittest.TestCase):
    def setUp(self):
        self.camera = kc.AslamCamera('pinhole', [120, 120, 160, 120],
                                     'radtan', [0, 0, 0, 0], [320, 240])
        self.grid = april.GridCalibrationTargetAprilgrid(3, 3, .0352, .3)

    def observation(self, depth, indices, pixel_bias=0):
        import aslam_cv as acv
        import numpy as np

        observation = acv.GridCalibrationTargetObservation(self.grid)
        for index in indices:
            observation.updateImagePoint(index, np.zeros(2))
        geometry = self.camera.geometry.projection()
        rotation = np.array([[0., 0, 1], [0., 1, 0], [-1., 0, 0]])
        positions = observation.getCornersTargetFrame() @ rotation.T + [0, -.05, depth]
        ids = [int(index) for index in observation.getCornersIdx()]
        for index, point in zip(ids, positions):
            if point[2] > 0:
                pixel = geometry.euclideanToKeypoint(point) + pixel_bias
                observation.updateImagePoint(index, pixel)
        front = [index for index, point in zip(ids, positions) if point[2] > 0]
        target_to_camera = np.eye(4)
        target_to_camera[:3, :3] = rotation
        target_to_camera[:3, 3] = [0, -.05, depth]
        return observation, front, target_to_camera

    def test_admits_positive_depth_without_mutating_the_shared_observations(self):
        import numpy as np
        import sm

        master, _, target_to_camera = self.observation(.20, range(36))
        view, front, _ = self.observation(.06, range(36))
        sparse, _, _ = self.observation(.06, front[:5])
        transform = np.eye(4)
        transform[2, 3] = -.14
        observations = [(0, master), (1, view), (2, sparse)]
        admitted = calibration.frontFacingObservations(
            [self.camera] * 3, [sm.Transformation(transform), sm.Transformation()],
            sm.Transformation(np.linalg.inv(target_to_camera)), observations, 1.0)
        self.assertGreaterEqual(len(front), april.MINIMUM_POSE_CORNERS)
        self.assertLess(len(front), 36)
        self.assertEqual([camera for camera, _ in admitted], [0, 1])
        self.assertIs(admitted[0][1], master)
        self.assertEqual(list(admitted[1][1].getCornersIdx()), front)
        self.assertEqual(list(view.getCornersIdx()), list(range(36)))

    def test_untrusted_pose_keeps_the_observations(self):
        import numpy as np
        import sm

        view, front, target_to_camera = self.observation(.06, range(36), pixel_bias=8)
        self.assertLess(len(front), 36)
        observations = [(0, view)]
        self.assertIs(calibration.frontFacingObservations(
            [self.camera], [], sm.Transformation(np.linalg.inv(target_to_camera)),
            observations, 1.0), observations)


class FixedMonoPoseTests(unittest.TestCase):
    def test_rejected_single_pose_restarts_before_native_removal(self):
        import aslam_backend as aopt
        from incremental_calibration import CalibrationOptimizationProblem, IncrementalEstimator
        import kalibr_errorterms as ket
        import numpy as np

        problem = CalibrationOptimizationProblem()
        point = aopt.EuclideanPointDv(np.array([1., 2., 3.]))
        point.setActive(True)
        problem.addDesignVariable(point, 0)
        problem.addErrorTerm(ket.EuclideanError(np.zeros(3), np.eye(3), point.toExpression()))
        fitter = object.__new__(calibration.CameraCalibration)
        fitter.poseOnly = True
        fitter.estimator = IncrementalEstimator(0)
        fitter.optimizerOptions = fitter.estimator.getOptimizerOptions()
        fitter.optimizerOptions.maxIterations = 0

        with self.assertRaises(calibration.OptimizationDiverged):
            fitter.addBatch(problem)
        self.assertEqual(fitter.estimator.getNumBatches(), 1)

    def test_retains_only_converged_pose_batches(self):
        fitter = object.__new__(calibration.CameraCalibration)
        fitter.optimizerOptions = SimpleNamespace(convergenceDeltaJ=0.01, maxIterations=50)
        fitter.poseOnly = True
        batch = object()
        forced, removed = [], []
        result = SimpleNamespace(batchAccepted=True, JStart=1., JFinal=1., numIterations=0)

        def add(problem, force):
            self.assertIs(problem, batch)
            forced.append(force)
            return result

        fitter.estimator = SimpleNamespace(addBatch=add, removeBatch=removed.append, getNumBatches=lambda: 2)
        self.assertTrue(fitter.addBatch(batch)[1])
        result.JFinal = float('nan')
        self.assertFalse(fitter.addBatch(batch)[1])
        result.JFinal = 1.2
        self.assertFalse(fitter.addBatch(batch)[1])
        result.JFinal, result.numIterations = 0.5, 50
        self.assertFalse(fitter.addBatch(batch)[1])
        self.assertEqual(removed, [batch] * 3)
        self.assertEqual(forced, [True] * 4)

        fitter.estimator.getNumBatches = lambda: 1
        with self.assertRaises(calibration.OptimizationDiverged):
            fitter.addBatch(batch)
        self.assertEqual(removed, [batch] * 3)

        fitter.poseOnly = False
        fitter.addBatch(batch)
        self.assertFalse(forced[-1])


class ObservedReprojectionErrors(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.random = np.random.RandomState(7)

    def corners(self, noise, observed=.8):
        def error():
            measured = self.random.uniform(0, 1000, 2)
            predicted = measured + self.random.normal(0, noise, 2)
            return SimpleNamespace(getMeasurement=lambda: measured,
                                   getPredictedMeasurement=lambda: predicted)
        return [error() if self.random.rand() < observed else None for _ in range(144)]

    def assertMatchesLegacy(self, calibrator, cam_id):
        import numpy as np
        from kalibr_camera_calibration import CameraUtils as utils
        observed, std = utils.getObservedReprojectionErrors(calibrator, cam_id)
        _, _, legacy = utils.getReprojectionErrors(calibrator, cam_id)
        self.assertEqual(std.tobytes(), utils.getReprojectionErrorStatistics(legacy)[1].tobytes())
        self.assertEqual(len(observed), len(legacy))
        for view, errors in zip(observed, legacy):
            if errors is None:
                self.assertIsNone(view)
                continue
            corners = [pidx for pidx, row in enumerate(errors) if row[0] is not None]
            self.assertEqual(view[0], corners)
            self.assertEqual(view[1].tobytes(),
                             np.array(errors[corners], dtype=float).reshape(-1, 2).tobytes())
        return std

    def test_matches_the_legacy_outlier_statistics_bit_for_bit_per_camera(self):
        views = [SimpleNamespace(rerrs={0: self.corners(.5), 1: self.corners(2., .6)})
                 for _ in range(150)]
        views[3].rerrs = {}
        views[4].rerrs[0] = [None] * 144
        views[5].rerrs[0] = self.corners(.5, observed=1)
        views[6].rerrs = {0: self.corners(.5)}
        views[7].rerrs = {1: self.corners(2.)}
        views[8].rerrs[1] = [None] * 144
        calibrator = SimpleNamespace(views=views)
        stds = [self.assertMatchesLegacy(calibrator, cam_id) for cam_id in (0, 1)]
        self.assertNotEqual(stds[0].tobytes(), stds[1].tobytes())

    def test_camera_without_observed_corners(self):
        import warnings
        import numpy as np
        from kalibr_camera_calibration import CameraUtils as utils
        calibrator = SimpleNamespace(views=[SimpleNamespace(rerrs={0: [None] * 144}),
                                            SimpleNamespace(rerrs={})])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            observed, std = utils.getObservedReprojectionErrors(calibrator, 0)
            _, legacy = utils.getReprojectionErrorStatistics(utils.getReprojectionErrors(calibrator, 0)[2])
        self.assertTrue(np.isnan(std).all() and np.isnan(legacy).all())
        self.assertEqual(observed[0][0], [])
        self.assertEqual(observed[0][1].shape, (0, 2))
        self.assertIsNone(observed[1])
        with self.assertRaisesRegex(RuntimeError, 'cam1 has no observed corners'):
            utils.getObservedReprojectionErrors(calibrator, 1)


class ReprojectionDiagnostics(unittest.TestCase):
    def test_euclidean_rms_weights_corners_and_preserves_missing_data(self):
        import aslam_cv_backend as acvb
        import json
        import numpy as np
        from kalibr_camera_calibration.CameraUtils import exportReprojectionDiagnostics
        def error(x, y):
            return SimpleNamespace(getMeasurement=lambda: np.array([x, y]),
                                   getPredictedMeasurement=lambda: np.zeros(2))
        projection = SimpleNamespace(cu=lambda: 1., cv=lambda: 3., fu=lambda: 2., fv=lambda: 3.)
        equidistant = SimpleNamespace(model=acvb.EquidistantPinhole,
                                      geometry=SimpleNamespace(projection=lambda: projection))
        calibrator = SimpleNamespace(cameras=[equidistant, SimpleNamespace(model=object())], views=[
            SimpleNamespace(timestamp=1.25, rerrs={0: [error(3, 4), None]}),
            SimpleNamespace(timestamp=2.5, rerrs={0: [error(0, 0), error(0, 12)]})])
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'diagnostics.json'
            exportReprojectionDiagnostics(calibrator, str(path))
            result = json.loads(path.read_text())
        self.assertAlmostEqual(result['cam0']['rms_px'], np.sqrt(169 / 3))
        self.assertEqual(result['cam0']['corners'], 3)
        self.assertEqual(result['cam0']['views'][0],
                         dict(timestamp_s=1.25, corners=1, rms_px=5.0, max_px=5.0))
        self.assertAlmostEqual(result['cam0']['max_observed_radius'], np.sqrt(9.25))
        self.assertEqual(result['cam1'], dict(views=[], corners=0, rms_px=None, max_observed_radius=None))


if __name__ == '__main__':
    unittest.main()
