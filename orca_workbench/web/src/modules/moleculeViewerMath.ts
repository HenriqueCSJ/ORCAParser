import {
  DEFAULT_MOLECULE_ROTATION
} from "../workbenchDomain";
import type {
  MoleculeProjection,
  MoleculeRotation
} from "../workbenchDomain";

export type MoleculeOrientationAxisKey = "x" | "y" | "z";

export type MoleculeOrientationAxisState = {
  key: MoleculeOrientationAxisKey;
  label: string;
  color: string;
  screenRight: number;
  screenUp: number;
  towardViewer: number;
  facing: "toward" | "away" | "in-plane";
};

export type MoleculeOrientationState = {
  projectionLabel: string;
  eulerDegrees: MoleculeRotation;
  axes: MoleculeOrientationAxisState[];
  matrix: number[][];
  convention: string;
};

type Matrix3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number]
];

function rotationX(angle: number): Matrix3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    [1, 0, 0],
    [0, c, -s],
    [0, s, c]
  ];
}

function rotationY(angle: number): Matrix3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    [c, 0, s],
    [0, 1, 0],
    [-s, 0, c]
  ];
}

function rotationZ(angle: number): Matrix3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    [c, -s, 0],
    [s, c, 0],
    [0, 0, 1]
  ];
}

function multiplyMatrix3(left: Matrix3, right: Matrix3): Matrix3 {
  return [
    [
      left[0][0] * right[0][0] + left[0][1] * right[1][0] + left[0][2] * right[2][0],
      left[0][0] * right[0][1] + left[0][1] * right[1][1] + left[0][2] * right[2][1],
      left[0][0] * right[0][2] + left[0][1] * right[1][2] + left[0][2] * right[2][2]
    ],
    [
      left[1][0] * right[0][0] + left[1][1] * right[1][0] + left[1][2] * right[2][0],
      left[1][0] * right[0][1] + left[1][1] * right[1][1] + left[1][2] * right[2][1],
      left[1][0] * right[0][2] + left[1][1] * right[1][2] + left[1][2] * right[2][2]
    ],
    [
      left[2][0] * right[0][0] + left[2][1] * right[1][0] + left[2][2] * right[2][0],
      left[2][0] * right[0][1] + left[2][1] * right[1][1] + left[2][2] * right[2][1],
      left[2][0] * right[0][2] + left[2][1] * right[1][2] + left[2][2] * right[2][2]
    ]
  ];
}

function clampUnit(value: number) {
  return Math.max(-1, Math.min(1, value));
}

function moleculeRotationMatrix(rotation: MoleculeRotation): Matrix3 {
  return multiplyMatrix3(rotationZ(rotation.z), multiplyMatrix3(rotationX(rotation.x), rotationY(rotation.y)));
}

function moleculeRotationFromMatrix(matrix: Matrix3): MoleculeRotation {
  return {
    x: Math.asin(clampUnit(matrix[2][1])),
    y: Math.atan2(-matrix[2][0], matrix[2][2]),
    z: Math.atan2(-matrix[0][1], matrix[1][1])
  };
}

export function applyMoleculeScreenRotation(rotation: MoleculeRotation, deltaRight: number, deltaDown: number, deltaRoll = 0): MoleculeRotation {
  const current = moleculeRotationMatrix(rotation);
  const screenDrag = multiplyMatrix3(
    rotationZ(deltaRoll),
    multiplyMatrix3(rotationX(deltaDown), rotationY(deltaRight))
  );
  return moleculeRotationFromMatrix(multiplyMatrix3(screenDrag, current));
}

export type MoleculePointProjector = (x: number, y: number, z: number) => { x: number; y: number; depth: number };

/** Cache projection coefficients once when projecting a batch of scene points. */
export function createMoleculePointProjector(
  projection: MoleculeProjection,
  rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION
): MoleculePointProjector {
  if (projection === "xy") {
    return (x, y, z) => ({ x, y, depth: z });
  }
  if (projection === "xz") {
    return (x, y, z) => ({ x, y: z, depth: y });
  }
  if (projection === "yz") {
    return (x, y, z) => ({ x: y, y: z, depth: x });
  }
  const matrix = moleculeRotationMatrix(projection === "free" ? rotation : DEFAULT_MOLECULE_ROTATION);
  return (x, y, z) => ({
    x: matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z,
    y: matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z,
    depth: matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z
  });
}

export function projectMoleculePoint(
  x: number,
  y: number,
  z: number,
  projection: MoleculeProjection,
  rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION
) {
  return createMoleculePointProjector(projection, rotation)(x, y, z);
}

function orientationComponent(value: number) {
  return Math.abs(value) < 0.0005 ? 0 : Number(value.toFixed(3));
}

function orientationFacing(depth: number): MoleculeOrientationAxisState["facing"] {
  if (depth > 0.35) {
    return "toward";
  }
  if (depth < -0.35) {
    return "away";
  }
  return "in-plane";
}

export function moleculeOrientationState(
  projection: MoleculeProjection,
  rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION
): MoleculeOrientationState {
  const projectPoint = createMoleculePointProjector(projection, rotation);
  const axes = [
    { key: "x" as const, label: "X", color: "#dc2626", vector: projectPoint(1, 0, 0) },
    { key: "y" as const, label: "Y", color: "#15803d", vector: projectPoint(0, 1, 0) },
    { key: "z" as const, label: "Z", color: "#2563eb", vector: projectPoint(0, 0, 1) }
  ].map((axis) => ({
    key: axis.key,
    label: axis.label,
    color: axis.color,
    screenRight: orientationComponent(axis.vector.x),
    screenUp: orientationComponent(axis.vector.y),
    towardViewer: orientationComponent(axis.vector.depth),
    facing: orientationFacing(axis.vector.depth)
  }));
  return {
    projectionLabel: projection === "free" ? "free rotation" : projection.toUpperCase(),
    eulerDegrees: {
      x: orientationComponent(rotation.x * 180 / Math.PI),
      y: orientationComponent(rotation.y * 180 / Math.PI),
      z: orientationComponent(rotation.z * 180 / Math.PI)
    },
    axes,
    matrix: axes.map((axis) => [axis.screenRight, axis.screenUp, axis.towardViewer]),
    convention: "Rows are molecular X/Y/Z unit axes expressed as screen-right, screen-up, and toward-viewer components after the active viewer projection."
  };
}

export function moleculeOrientationExport(projection: MoleculeProjection, rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION) {
  const state = moleculeOrientationState(projection, rotation);
  return {
    convention: state.convention,
    matrix: state.matrix,
    axes: state.axes.map((axis) => ({
      key: axis.key,
      label: axis.label,
      color: axis.color,
      screen_right: axis.screenRight,
      screen_up: axis.screenUp,
      toward_viewer: axis.towardViewer,
      facing: axis.facing
    }))
  };
}

export function orientationAxisText(axis: MoleculeOrientationAxisState) {
  return `${axis.label} ${formatOrientationSignedNumber(axis.screenRight)}, ${formatOrientationSignedNumber(axis.screenUp)}, ${formatOrientationSignedNumber(axis.towardViewer)}`;
}

export function formatOrientationSignedNumber(value: number) {
  if (Object.is(value, -0) || value === 0) {
    return "0.000";
  }
  return `${value > 0 ? "+" : ""}${value.toFixed(3)}`;
}
