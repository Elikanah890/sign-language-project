import { FaceLandmarker, FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";

let poseLm: any = null;
let handLm: any = null;
let faceLm: any = null;
let creating: Promise<void> | null = null;

export async function ensureLandmarkers(): Promise<void> {
  if (poseLm && handLm && faceLm) return;
  if (!creating) {
    creating = (async () => {
      const fileset = await FilesetResolver.forVisionTasks("/mediapipe/wasm");
      const createHand = (delegate: "GPU" | "CPU") =>
        HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.25,
          minHandPresenceConfidence: 0.25,
          minTrackingConfidence: 0.25,
        });
      const createPose = (delegate: "GPU" | "CPU") =>
        PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "/models/pose_landmarker_lite.task", delegate },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.25,
          minPosePresenceConfidence: 0.25,
          minTrackingConfidence: 0.25,
        });
      const createFace = (delegate: "GPU" | "CPU") =>
        FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "/models/face_landmarker.task", delegate },
          runningMode: "VIDEO",
          numFaces: 1,
          minFaceDetectionConfidence: 0.3,
          minFacePresenceConfidence: 0.3,
          minTrackingConfidence: 0.3,
        });
      try {
        handLm = await createHand("GPU");
        poseLm = await createPose("GPU");
        faceLm = await createFace("GPU");
      } catch {
        handLm = await createHand("CPU");
        poseLm = await createPose("CPU");
        faceLm = await createFace("CPU");
      }
    })();
  }
  await creating;
}

let tsCounter = Math.round(performance.now());

export function nextMediaPipeTs(): number {
  tsCounter = Math.max(tsCounter + 2, Math.round(performance.now()));
  return tsCounter;
}

export interface Landmarkers {
  pose: any;
  hand: any;
  face: any;
}

export function getLandmarkers(): Landmarkers {
  return { pose: poseLm, hand: handLm, face: faceLm };
}

export function landmarkersReady(): boolean {
  return !!(poseLm && handLm);
}

export function closeLandmarkers(): void {
  try {
    poseLm?.close?.();
    handLm?.close?.();
    faceLm?.close?.();
  } catch {
    // best effort cleanup
  }
  poseLm = null;
  handLm = null;
  faceLm = null;
  creating = null;
}
