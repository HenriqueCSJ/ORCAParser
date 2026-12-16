import * as THREE from "three";

export type MoleculeInstanceSlot<M extends THREE.Material> = {
  mesh: THREE.InstancedMesh<THREE.BufferGeometry, M>;
  variant: string;
};

/** Keep GPU allocations through camera movement and ordinary visibility changes. */
export function retainMoleculeInstances<M extends THREE.Material>(
  group: THREE.Group,
  current: MoleculeInstanceSlot<M> | undefined,
  count: number,
  variant: string,
  create: (capacity: number) => THREE.InstancedMesh<THREE.BufferGeometry, M>
): MoleculeInstanceSlot<M> | undefined {
  if (current && current.variant === variant && count <= current.mesh.instanceMatrix.count) {
    current.mesh.count = count;
    current.mesh.visible = count > 0;
    return current;
  }
  if (current) {
    group.remove(current.mesh);
    current.mesh.dispose();
    current.mesh.geometry.dispose();
    current.mesh.material.dispose();
  }
  if (!count) return undefined;
  // A small amount of spare capacity prevents repeated reallocation when dash
  // counts cross a boundary during rotation or filters reveal a few more atoms.
  const capacity = 2 ** Math.ceil(Math.log2(count));
  const mesh = create(capacity);
  mesh.count = count;
  mesh.frustumCulled = false;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  group.add(mesh);
  return { mesh, variant };
}
