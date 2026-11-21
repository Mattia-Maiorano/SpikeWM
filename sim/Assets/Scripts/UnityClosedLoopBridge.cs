using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

namespace SPWM.Robotics
{
    [Serializable]
    public class BridgeRequest
    {
        public string cmd;
        public int trajectory_id;
        public bool has_payload_mass_override;
        public float payload_mass_override;
        public float friction_scale = 1.0f;
        public int warmup_steps;
        public bool return_warmup_events;
        public bool use_compute_shader;
        public float[] action_u_t;
        public bool attach_payload;
        public bool has_dq_target;
        public float[] dq_target;
        public float stiffness_mult = 1.0f;
        public float damping_mult = 1.0f;
        public int step_index;
        public int total_steps = 105;
    }

    [Serializable]
    public class BridgeResponse
    {
        public string status;
        public string error;
        public float[] q_phys;
        public float[] dq_phys;
        public string events_b64;
        public string warmup_events_b64;
        public float[] ee_pose;
        public float payload_mass;
        public string payload_shape;
        public int grasp_lock_step;
        public float[] u_waypoint;
    }

    /// <summary>
    /// Deterministic synchronous localhost TCP closed-loop bridge exposing real Unity 6000.5.7f1
    /// PhysX 4 Featherstone ArticulationBody physics and dual-camera 3D RenderTexture / ComputeShader
    /// neuromorphic event rendering to Python MPPI evaluation scripts.
    ///
    /// Protocol framing: 4-byte little-endian uint32 length prefix + UTF-8 JSON payload.
    /// </summary>
    public class UnityClosedLoopBridge : MonoBehaviour
    {
        private const float PhysicsDt = 0.05f;
        private const int PhysicsSubSteps = 5;
        private const int SequenceLength = 105;

        private ArticulatedRobotRig _robotRig;
        private ActionConditionedController _controller;
        private ProceduralObjectSpawner _spawner;
        private NeuromorphicEventBridge _eventBridge;
        private NeuromorphicEventBridge _wristEventBridge;
        private ComputeShader _computeShaderAsset;

        private float[] _canonicalStiffness;
        private float[] _canonicalDamping;
        private float[] _canonicalJointFriction;
        private float[] _canonicalAngularDamping;
        private float _activeFrictionScale = 1.0f;
        private bool _episodeInitialized;

        public void Configure(
            ArticulatedRobotRig robotRig,
            ActionConditionedController controller,
            ProceduralObjectSpawner spawner,
            NeuromorphicEventBridge eventBridge,
            NeuromorphicEventBridge wristEventBridge,
            ComputeShader computeShaderAsset)
        {
            _robotRig = robotRig ?? throw new ArgumentNullException(nameof(robotRig));
            _controller = controller ?? throw new ArgumentNullException(nameof(controller));
            _spawner = spawner ?? throw new ArgumentNullException(nameof(spawner));
            _eventBridge = eventBridge ?? throw new ArgumentNullException(nameof(eventBridge));
            _wristEventBridge = wristEventBridge ?? throw new ArgumentNullException(nameof(wristEventBridge));
            _computeShaderAsset = computeShaderAsset;

            // Prevent MonoBehaviour.FixedUpdate from overwriting xDrive during closed-loop Physics.Simulate calls.
            _controller.enabled = false;

            IReadOnlyList<ArticulationBody> joints = _robotRig.ActuatedJoints;
            int dof = joints.Count;
            if (dof != ArticulatedRobotRig.CanonicalJointCount)
            {
                throw new InvalidOperationException(
                    $"Expected {ArticulatedRobotRig.CanonicalJointCount} actuated joints, found {dof}.");
            }

            _canonicalStiffness = new float[dof];
            _canonicalDamping = new float[dof];
            _canonicalJointFriction = new float[dof];
            _canonicalAngularDamping = new float[dof];
            for (int i = 0; i < dof; i++)
            {
                _canonicalStiffness[i] = joints[i].xDrive.stiffness;
                _canonicalDamping[i] = joints[i].xDrive.damping;
                _canonicalJointFriction[i] = joints[i].jointFriction;
                _canonicalAngularDamping[i] = joints[i].angularDamping;
            }
        }

        public void RunServer(int port)
        {
            if (port <= 0 || port > 65535)
            {
                throw new ArgumentOutOfRangeException(nameof(port), $"Invalid bridge port: {port}");
            }

            Time.fixedDeltaTime = PhysicsDt / PhysicsSubSteps;
            Physics.simulationMode = SimulationMode.Script;

            var listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            Debug.Log($"[UnityClosedLoopBridge] Listening synchronously on 127.0.0.1:{port}");

            bool running = true;
            try
            {
                while (running)
                {
                    using (TcpClient client = listener.AcceptTcpClient())
                    {
                        client.NoDelay = true;
                        using (NetworkStream stream = client.GetStream())
                        {
                            while (running)
                            {
                                byte[] reqBytes = ReadFramedMessage(stream);
                                if (reqBytes == null)
                                {
                                    // Client disconnected cleanly; keep listening unless shutdown requested.
                                    break;
                                }

                                string reqJson = Encoding.UTF8.GetString(reqBytes);
                                BridgeResponse resp = HandleJsonRequest(reqJson, out bool shouldShutdown);
                                string respJson = JsonUtility.ToJson(resp, prettyPrint: false);
                                byte[] respBytes = Encoding.UTF8.GetBytes(respJson);
                                WriteFramedMessage(stream, respBytes);

                                if (shouldShutdown)
                                {
                                    running = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            finally
            {
                listener.Stop();
                Physics.simulationMode = SimulationMode.FixedUpdate;
                Debug.Log("[UnityClosedLoopBridge] Server stopped cleanly.");
            }
        }

        private BridgeResponse HandleJsonRequest(string reqJson, out bool shouldShutdown)
        {
            shouldShutdown = false;
            try
            {
                BridgeRequest req = JsonUtility.FromJson<BridgeRequest>(reqJson);
                if (req == null || string.IsNullOrEmpty(req.cmd))
                {
                    return ErrorResponse("Invalid request JSON or missing 'cmd'.");
                }

                switch (req.cmd)
                {
                    case "ping":
                        return new BridgeResponse { status = "ok" };
                    case "shutdown":
                        shouldShutdown = true;
                        return new BridgeResponse { status = "ok" };
                    case "reset":
                        return HandleReset(req);
                    case "step":
                        return HandleStep(req);
                    case "replay_waypoint_step":
                        return HandleReplayWaypointStep(req);
                    default:
                        return ErrorResponse($"Unknown bridge command: '{req.cmd}'.");
                }
            }
            catch (Exception ex)
            {
                return ErrorResponse($"{ex.GetType().Name}: {ex.Message}");
            }
        }

        private BridgeResponse HandleReset(BridgeRequest req)
        {
            if (!IsFinitePositive(req.friction_scale))
            {
                return ErrorResponse($"friction_scale must be finite and > 0, got {req.friction_scale}.");
            }
            if (req.warmup_steps < 0 || req.warmup_steps >= SequenceLength)
            {
                return ErrorResponse($"warmup_steps must be in [0, {SequenceLength - 1}], got {req.warmup_steps}.");
            }
            if (req.has_payload_mass_override && !IsFinitePositive(req.payload_mass_override))
            {
                return ErrorResponse($"payload_mass_override must be finite and > 0, got {req.payload_mass_override}.");
            }

            _activeFrictionScale = req.friction_scale;

            if (req.use_compute_shader)
            {
                if (_computeShaderAsset == null)
                {
                    return ErrorResponse("use_compute_shader=true requested, but EventCameraLogDiff.compute is null.");
                }
                if (!SystemInfo.supportsComputeShaders)
                {
                    return ErrorResponse("use_compute_shader=true requested, but SystemInfo.supportsComputeShaders is false.");
                }
                _eventBridge.EventComputeShader = _computeShaderAsset;
                _wristEventBridge.EventComputeShader = _computeShaderAsset;
            }
            else
            {
                _eventBridge.EventComputeShader = null;
                _wristEventBridge.EventComputeShader = null;
            }

            // Restore canonical joint friction/damping/stiffness before applying friction_scale
            RestoreAndScaleJointProperties(_activeFrictionScale);

            int seed = req.trajectory_id;
            _robotRig.ResetToDeterministicPose(seed: seed);
            SpawnedPayloadSpec payloadSpec = _spawner.SpawnEpisodePayload(episodeSeed: seed, rig: _robotRig);

            float activeMass = payloadSpec.Mass;
            if (req.has_payload_mass_override)
            {
                Rigidbody rb = _spawner.ActivePayloadRigidbody;
                if (rb == null)
                {
                    return ErrorResponse("ActivePayloadRigidbody is null after SpawnEpisodePayload.");
                }
                rb.mass = req.payload_mass_override;
                rb.ResetInertiaTensor();
                activeMass = req.payload_mass_override;
                payloadSpec.Mass = req.payload_mass_override;
            }

            _controller.InitializeControllerState(seed: seed, payloadSpec: payloadSpec);
            _controller.enabled = false;

            // Aim global anthropomorphic eye-level camera identically to RoboticTelemetryLogger
            Vector3 baseOrigin = _robotRig.transform.position;
            Vector3 headPos = ArticulatedRobotRig.GetAnthropomorphicHeadPosition(baseOrigin);
            Vector3 lookTarget = payloadSpec.StartPosition;
            Vector3 forwardDir = (lookTarget - headPos).normalized;
            Quaternion headRot = forwardDir.sqrMagnitude > 1e-6f
                ? Quaternion.LookRotation(forwardDir, Vector3.up)
                : Quaternion.identity;
            _eventBridge.transform.SetPositionAndRotation(headPos, headRot);

            _eventBridge.ResetSensorBaseline();
            _wristEventBridge.ResetSensorBaseline();

            int numEventFloats = 4 * _eventBridge.SensorWidth * _eventBridge.SensorHeight;
            float[] warmupEventsBuffer = req.return_warmup_events
                ? new float[(req.warmup_steps + 1) * numEventFloats]
                : null;

            float[] lastEvents = null;
            for (int t = 0; t < req.warmup_steps; t++)
            {
                _controller.StepWaypointController(t, SequenceLength, PhysicsDt);
                _controller.ApplyActionsToJoints();
                ScaleActiveDriveDamping(_activeFrictionScale);

                var (stepEvents, _, _, _) = _eventBridge.CaptureDualStep(_wristEventBridge);
                if (warmupEventsBuffer != null)
                {
                    Array.Copy(stepEvents, 0, warmupEventsBuffer, t * numEventFloats, numEventFloats);
                }
                lastEvents = stepEvents;

                for (int s = 0; s < PhysicsSubSteps; s++)
                {
                    Physics.Simulate(PhysicsDt / PhysicsSubSteps);
                }
            }

            // Capture the live dual-camera frame at t = warmup_steps (matching t=0 when warmup_steps=0)
            var (currEvents, _, _, _) = _eventBridge.CaptureDualStep(_wristEventBridge);
            if (warmupEventsBuffer != null)
            {
                Array.Copy(currEvents, 0, warmupEventsBuffer, req.warmup_steps * numEventFloats, numEventFloats);
            }
            lastEvents = currEvents;

            _episodeInitialized = true;

            float[] qPhys = _robotRig.GetJointPositions();
            float[] dqPhys = _robotRig.GetJointVelocities();
            float[] eePose = GetEndEffectorPoseRowMajor();
            ValidateFiniteArray(qPhys, "q_phys");
            ValidateFiniteArray(dqPhys, "dq_phys");
            ValidateFiniteArray(lastEvents, "events");
            ValidateFiniteArray(eePose, "ee_pose");

            return new BridgeResponse
            {
                status = "ok",
                q_phys = qPhys,
                dq_phys = dqPhys,
                events_b64 = FloatArrayToBase64(lastEvents),
                warmup_events_b64 = warmupEventsBuffer != null ? FloatArrayToBase64(warmupEventsBuffer) : string.Empty,
                ee_pose = eePose,
                payload_mass = activeMass,
                payload_shape = payloadSpec.Shape.ToString(),
                grasp_lock_step = _controller.ActiveGraspLockStep,
            };
        }

        private BridgeResponse HandleStep(BridgeRequest req)
        {
            if (!_episodeInitialized)
            {
                return ErrorResponse("step() called before reset().");
            }
            int dof = _robotRig.JointCount;
            if (req.action_u_t == null || req.action_u_t.Length != dof)
            {
                int got = req.action_u_t == null ? 0 : req.action_u_t.Length;
                return ErrorResponse($"Expected action_u_t of length {dof}, got {got}.");
            }
            ValidateFiniteArray(req.action_u_t, "action_u_t");
            if (req.has_dq_target)
            {
                if (req.dq_target == null || req.dq_target.Length != dof)
                {
                    int got = req.dq_target == null ? 0 : req.dq_target.Length;
                    return ErrorResponse($"Expected dq_target of length {dof}, got {got}.");
                }
                ValidateFiniteArray(req.dq_target, "dq_target");
            }
            if (!IsFinitePositive(req.stiffness_mult) || !IsFinitePositive(req.damping_mult))
            {
                return ErrorResponse(
                    $"stiffness_mult ({req.stiffness_mult}) and damping_mult ({req.damping_mult}) must be finite and > 0.");
            }

            if (req.attach_payload && !_spawner.IsPayloadGrasped)
            {
                _spawner.EnsureRigidGrasp(_robotRig);
            }

            IReadOnlyList<ArticulationBody> joints = _robotRig.ActuatedJoints;
            for (int i = 0; i < dof; i++)
            {
                ArticulationBody joint = joints[i];
                var drive = joint.xDrive;
                float u_i = Mathf.Clamp(req.action_u_t[i], -1.0f, 1.0f);
                float targetRad = u_i * ArticulatedRobotRig.MaxJointAngleRad;
                drive.target = targetRad * Mathf.Rad2Deg;
                drive.targetVelocity = req.has_dq_target ? (req.dq_target[i] * Mathf.Rad2Deg) : 0.0f;
                drive.stiffness = _canonicalStiffness[i] * req.stiffness_mult;
                drive.damping = _canonicalDamping[i] * req.damping_mult * _activeFrictionScale;
                joint.xDrive = drive;
            }

            float subStepDt = PhysicsDt / PhysicsSubSteps;
            for (int s = 0; s < PhysicsSubSteps; s++)
            {
                Physics.Simulate(subStepDt);
            }

            float[] qPhys = _robotRig.GetJointPositions();
            float[] dqPhys = _robotRig.GetJointVelocities();
            var (events, _, _, _) = _eventBridge.CaptureDualStep(_wristEventBridge);
            float[] eePose = GetEndEffectorPoseRowMajor();

            ValidateFiniteArray(qPhys, "q_phys");
            ValidateFiniteArray(dqPhys, "dq_phys");
            ValidateFiniteArray(events, "events");
            ValidateFiniteArray(eePose, "ee_pose");

            return new BridgeResponse
            {
                status = "ok",
                q_phys = qPhys,
                dq_phys = dqPhys,
                events_b64 = FloatArrayToBase64(events),
                ee_pose = eePose,
                payload_mass = _spawner.ActivePayloadRigidbody != null ? _spawner.ActivePayloadRigidbody.mass : 0.0f,
                payload_shape = _spawner.CurrentSpec.Shape.ToString(),
                grasp_lock_step = _controller.ActiveGraspLockStep,
            };
        }

        private BridgeResponse HandleReplayWaypointStep(BridgeRequest req)
        {
            if (!_episodeInitialized)
            {
                return ErrorResponse("replay_waypoint_step() called before reset().");
            }
            int total = req.total_steps > 0 ? req.total_steps : SequenceLength;
            float[] u = _controller.StepWaypointController(req.step_index, total, PhysicsDt);
            _controller.ApplyActionsToJoints();
            ScaleActiveDriveDamping(_activeFrictionScale);

            float subStepDt = PhysicsDt / PhysicsSubSteps;
            for (int s = 0; s < PhysicsSubSteps; s++)
            {
                Physics.Simulate(subStepDt);
            }

            float[] qPhys = _robotRig.GetJointPositions();
            float[] dqPhys = _robotRig.GetJointVelocities();
            var (events, _, _, _) = _eventBridge.CaptureDualStep(_wristEventBridge);
            float[] eePose = GetEndEffectorPoseRowMajor();

            ValidateFiniteArray(qPhys, "q_phys");
            ValidateFiniteArray(dqPhys, "dq_phys");
            ValidateFiniteArray(events, "events");
            ValidateFiniteArray(eePose, "ee_pose");

            return new BridgeResponse
            {
                status = "ok",
                q_phys = qPhys,
                dq_phys = dqPhys,
                events_b64 = FloatArrayToBase64(events),
                ee_pose = eePose,
                payload_mass = _spawner.ActivePayloadRigidbody != null ? _spawner.ActivePayloadRigidbody.mass : 0.0f,
                payload_shape = _spawner.CurrentSpec.Shape.ToString(),
                grasp_lock_step = _controller.ActiveGraspLockStep,
                u_waypoint = u,
            };
        }

        private void RestoreAndScaleJointProperties(float frictionScale)
        {
            IReadOnlyList<ArticulationBody> joints = _robotRig.ActuatedJoints;
            for (int i = 0; i < joints.Count; i++)
            {
                ArticulationBody joint = joints[i];
                joint.jointFriction = _canonicalJointFriction[i] * frictionScale;
                joint.angularDamping = _canonicalAngularDamping[i] * frictionScale;
                var drive = joint.xDrive;
                drive.stiffness = _canonicalStiffness[i];
                drive.damping = _canonicalDamping[i] * frictionScale;
                joint.xDrive = drive;
            }
        }

        private void ScaleActiveDriveDamping(float frictionScale)
        {
            if (Mathf.Approximately(frictionScale, 1.0f))
            {
                return;
            }
            IReadOnlyList<ArticulationBody> joints = _robotRig.ActuatedJoints;
            for (int i = 0; i < joints.Count; i++)
            {
                var drive = joints[i].xDrive;
                drive.damping *= frictionScale;
                joints[i].xDrive = drive;
            }
        }

        private float[] GetEndEffectorPoseRowMajor()
        {
            Transform ee = _robotRig.EndEffectorTransform;
            Matrix4x4 m = Matrix4x4.TRS(ee.position, ee.rotation, Vector3.one);
            return new float[16]
            {
                m.m00, m.m01, m.m02, m.m03,
                m.m10, m.m11, m.m12, m.m13,
                m.m20, m.m21, m.m22, m.m23,
                m.m30, m.m31, m.m32, m.m33
            };
        }

        private static string FloatArrayToBase64(float[] data)
        {
            byte[] bytes = new byte[data.Length * sizeof(float)];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            return Convert.ToBase64String(bytes);
        }

        private static bool IsFinitePositive(float val)
        {
            return !float.IsNaN(val) && !float.IsInfinity(val) && val > 0.0f;
        }

        private static void ValidateFiniteArray(float[] arr, string name)
        {
            if (arr == null)
            {
                throw new InvalidOperationException($"Array '{name}' is null.");
            }
            for (int i = 0; i < arr.Length; i++)
            {
                if (float.IsNaN(arr[i]) || float.IsInfinity(arr[i]))
                {
                    throw new InvalidOperationException(
                        $"Non-finite float detected in '{name}' at index {i}: {arr[i]}.");
                }
            }
        }

        private static BridgeResponse ErrorResponse(string message)
        {
            return new BridgeResponse
            {
                status = "error",
                error = message,
            };
        }

        private static byte[] ReadFramedMessage(NetworkStream stream)
        {
            byte[] header = ReadExact(stream, 4, allowZeroOnStart: true);
            if (header == null)
            {
                return null;
            }
            uint len = BitConverter.ToUInt32(header, 0);
            if (len == 0 || len > 64 * 1024 * 1024)
            {
                throw new InvalidDataException($"Invalid IPC frame length: {len}");
            }
            return ReadExact(stream, (int)len, allowZeroOnStart: false);
        }

        private static byte[] ReadExact(NetworkStream stream, int numBytes, bool allowZeroOnStart)
        {
            byte[] buf = new byte[numBytes];
            int offset = 0;
            while (offset < numBytes)
            {
                int read = stream.Read(buf, offset, numBytes - offset);
                if (read == 0)
                {
                    if (allowZeroOnStart && offset == 0)
                    {
                        return null;
                    }
                    throw new EndOfStreamException(
                        $"Unexpected EOF while reading {numBytes} bytes (got {offset}).");
                }
                offset += read;
            }
            return buf;
        }

        private static void WriteFramedMessage(NetworkStream stream, byte[] payload)
        {
            byte[] header = BitConverter.GetBytes((uint)payload.Length);
            stream.Write(header, 0, 4);
            stream.Write(payload, 0, payload.Length);
            stream.Flush();
        }
    }
}
