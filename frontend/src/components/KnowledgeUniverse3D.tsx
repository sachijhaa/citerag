import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { GraphNode, KnowledgeGraphData } from "../types";

interface KnowledgeUniverse3DProps {
  graph: KnowledgeGraphData | null;
  highlightedChunkIds?: string[];
  abstained?: boolean;
  isStreaming?: boolean;
  filterDocId?: string | null;
  interactive?: boolean;
  onSelectNode?: (node: GraphNode) => void;
  className?: string;
}

export const KnowledgeUniverse3D: React.FC<KnowledgeUniverse3DProps> = ({
  graph,
  highlightedChunkIds = [],
  abstained = false,
  isStreaming = false,
  filterDocId = null,
  interactive = true,
  onSelectNode,
  className = "",
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hovered, setHovered] = useState<{ label: string; sub: string; x: number; y: number } | null>(null);

  const highlightSetRef = useRef<Set<string>>(new Set(highlightedChunkIds));
  const abstainedRef = useRef(abstained);
  const streamingRef = useRef(isStreaming);
  const filterDocRef = useRef<string | null>(filterDocId);
  const onSelectRef = useRef(onSelectNode);

  useEffect(() => {
    highlightSetRef.current = new Set(highlightedChunkIds);
  }, [highlightedChunkIds]);

  useEffect(() => {
    abstainedRef.current = abstained;
  }, [abstained]);

  useEffect(() => {
    streamingRef.current = isStreaming;
  }, [isStreaming]);

  useEffect(() => {
    filterDocRef.current = filterDocId;
  }, [filterDocId]);

  useEffect(() => {
    onSelectRef.current = onSelectNode;
  }, [onSelectNode]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x05070e, 0.022);

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 200);
    camera.position.set(0, 6.5, 22);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    container.appendChild(renderer.domElement);

    // Lighting
    const ambient = new THREE.AmbientLight(0x8ba4ff, 0.85);
    scene.add(ambient);
    const pointCyan = new THREE.PointLight(0x22d3ee, 2.4, 45);
    pointCyan.position.set(0, 4, 0);
    scene.add(pointCyan);
    const pointViolet = new THREE.PointLight(0xa78bfa, 1.8, 50);
    pointViolet.position.set(-12, 8, -10);
    scene.add(pointViolet);

    const universe = new THREE.Group();
    scene.add(universe);

    // Central neural query core (icosahedron wireframe + inner glowing sphere)
    const coreGeom = new THREE.IcosahedronGeometry(1.15, 1);
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      wireframe: true,
      transparent: true,
      opacity: 0.72,
    });
    const coreMesh = new THREE.Mesh(coreGeom, coreMat);
    universe.add(coreMesh);

    const innerGeom = new THREE.SphereGeometry(0.68, 24, 24);
    const innerMat = new THREE.MeshStandardMaterial({
      color: 0x0ea5e9,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.4,
      roughness: 0.2,
      metalness: 0.8,
      transparent: true,
      opacity: 0.9,
    });
    const innerCore = new THREE.Mesh(innerGeom, innerMat);
    universe.add(innerCore);

    // Orbital gyroscopic rings around core
    const ringMat1 = new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.24 });
    const ring1 = new THREE.Mesh(new THREE.TorusGeometry(2.1, 0.025, 12, 96), ringMat1);
    ring1.rotation.x = Math.PI / 2.2;
    universe.add(ring1);

    const ringMat2 = new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.22 });
    const ring2 = new THREE.Mesh(new THREE.TorusGeometry(2.9, 0.02, 12, 96), ringMat2);
    ring2.rotation.y = Math.PI / 3;
    ring2.rotation.x = Math.PI / 4;
    universe.add(ring2);

    const ringMat3 = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.14 });
    const ring3 = new THREE.Mesh(new THREE.TorusGeometry(8.5, 0.018, 12, 128), ringMat3);
    ring3.rotation.x = Math.PI / 2;
    universe.add(ring3);

    // Cosmic starfield dust
    const starCount = 650;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const r = 18 + Math.random() * 48;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPos[i * 3 + 1] = r * Math.cos(phi);
      starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const starGeom = new THREE.BufferGeometry();
    starGeom.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({ color: 0xcbd5e1, size: 0.11, transparent: true, opacity: 0.5 });
    const stars = new THREE.Points(starGeom, starMat);
    scene.add(stars);

    // Build corpus document & chunk nodes
    const nodeMeshes: Array<{ mesh: THREE.Mesh; node: GraphNode; baseColor: THREE.Color; baseScale: number }> = [];
    const nodePosMap = new Map<string, THREE.Vector3>();
    const pickables: THREE.Mesh[] = [];
    const docSphereGeom = new THREE.OctahedronGeometry(0.92, 1);
    const chunkGeom = new THREE.SphereGeometry(0.32, 16, 16);
    const tableGeom = new THREE.BoxGeometry(0.46, 0.46, 0.46);

    if (graph?.nodes?.length) {
      for (const n of graph.nodes) {
        const col = new THREE.Color(n.color || "#22d3ee");
        const geom = n.type === "document" ? docSphereGeom : n.chunk_type === "table" ? tableGeom : chunkGeom;
        const mat = new THREE.MeshStandardMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: n.type === "document" ? 0.65 : 0.35,
          roughness: 0.25,
          metalness: 0.6,
          transparent: true,
          opacity: n.type === "document" ? 0.94 : 0.78,
        });
        const mesh = new THREE.Mesh(geom, mat);
        mesh.position.set(n.position[0], n.position[1], n.position[2]);
        const baseScale = n.type === "document" ? 1.05 : 0.95;
        mesh.scale.setScalar(baseScale);
        mesh.userData = { node: n };
        universe.add(mesh);
        nodeMeshes.push({ mesh, node: n, baseColor: col, baseScale });
        nodePosMap.set(n.id, mesh.position.clone());
        pickables.push(mesh);
      }

      // Constellation edges
      const linePositions: number[] = [];
      const versionPositions: number[] = [];
      for (const e of graph.edges) {
        const a = nodePosMap.get(e.source);
        const b = nodePosMap.get(e.target);
        if (!a || !b) continue;
        if (e.type === "version") {
          versionPositions.push(a.x, a.y, a.z, b.x, b.y, b.z);
        } else {
          linePositions.push(a.x, a.y, a.z, b.x, b.y, b.z);
        }
      }
      if (linePositions.length) {
        const lg = new THREE.BufferGeometry();
        lg.setAttribute("position", new THREE.Float32BufferAttribute(linePositions, 3));
        const lm = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.14 });
        universe.add(new THREE.LineSegments(lg, lm));
      }
      if (versionPositions.length) {
        const vg = new THREE.BufferGeometry();
        vg.setAttribute("position", new THREE.Float32BufferAttribute(versionPositions, 3));
        const vm = new THREE.LineBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.65 });
        universe.add(new THREE.LineSegments(vg, vm));
      }
    }

    // Dynamic laser beams from central core to highlighted/cited chunks
    const beamsGroup = new THREE.Group();
    universe.add(beamsGroup);
    let lastBeamKey = "";

    // Camera orbit interaction
    let isDragging = false;
    let prevX = 0;
    let prevY = 0;
    let targetRotY = 0;
    let targetRotX = 0.22;
    let currentRotY = 0;
    let currentRotX = 0.22;
    let targetZoom = interactive ? 20.5 : 23.5;

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2(-10, -10);

    const onPointerDown = (e: PointerEvent) => {
      if (!interactive) return;
      isDragging = true;
      prevX = e.clientX;
      prevY = e.clientY;
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (isDragging && interactive) {
        const dx = e.clientX - prevX;
        const dy = e.clientY - prevY;
        targetRotY += dx * 0.0065;
        targetRotX = Math.max(-0.9, Math.min(0.9, targetRotX + dy * 0.005));
        prevX = e.clientX;
        prevY = e.clientY;
      }

      if (interactive && pickables.length) {
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(pickables, false);
        if (hits.length > 0) {
          const n = hits[0].object.userData.node as GraphNode;
          renderer.domElement.style.cursor = "pointer";
          setHovered({
            label: n.label,
            sub: n.type === "document" ? `${n.version} · ${n.chunk_count ?? 0} chunks` : `${n.chunk_type === "table" ? "TABLE" : "PASSAGE"} · ${n.version}`,
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
          });
        } else {
          renderer.domElement.style.cursor = isDragging ? "grabbing" : "grab";
          setHovered(null);
        }
      }
    };

    const onPointerUp = () => {
      isDragging = false;
    };

    const onClick = () => {
      if (!interactive || !pickables.length || !onSelectRef.current) return;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      if (hits.length > 0) {
        const n = hits[0].object.userData.node as GraphNode;
        onSelectRef.current(n);
      }
    };

    const onWheel = (e: WheelEvent) => {
      if (!interactive) return;
      e.preventDefault();
      targetZoom = Math.max(9.5, Math.min(34, targetZoom + e.deltaY * 0.015));
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    renderer.domElement.addEventListener("click", onClick);
    renderer.domElement.addEventListener("wheel", onWheel, { passive: false });

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    // Animation loop
    let animId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

      if (!isDragging) {
        targetRotY += streamingRef.current ? 0.0065 : 0.0018;
      }
      currentRotY += (targetRotY - currentRotY) * 0.06;
      currentRotX += (targetRotX - currentRotX) * 0.06;
      universe.rotation.y = currentRotY;
      universe.rotation.x = currentRotX;
      camera.position.z += (targetZoom - camera.position.z) * 0.07;

      // Central core pulse (amber shield on abstention, bright emerald/cyan on active)
      const coreColor = abstainedRef.current ? 0xfbbf24 : streamingRef.current ? 0x34d399 : 0x22d3ee;
      coreMat.color.setHex(coreColor);
      innerMat.emissive.setHex(coreColor);
      pointCyan.color.setHex(coreColor);
      const pulse = 1 + Math.sin(t * (streamingRef.current ? 5.2 : 2.1)) * (streamingRef.current ? 0.14 : 0.05);
      coreMesh.scale.setScalar(pulse);
      coreMesh.rotation.y = -t * 0.45;
      coreMesh.rotation.z = t * 0.25;
      ring1.rotation.z = t * 0.28;
      ring2.rotation.z = -t * 0.22;
      stars.rotation.y = t * 0.008;

      // Update highlighted node glow & doc filtering
      const hSet = highlightSetRef.current;
      const fDoc = filterDocRef.current;
      const beamKey = [...hSet].sort().join(",");
      if (beamKey !== lastBeamKey) {
        lastBeamKey = beamKey;
        while (beamsGroup.children.length > 0) {
          const child = beamsGroup.children[0] as THREE.Line;
          child.geometry.dispose();
          beamsGroup.remove(child);
        }
        hSet.forEach((cid) => {
          const targetPos = nodePosMap.get(cid);
          if (!targetPos) return;
          const beamGeom = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), targetPos]);
          const beamMat = new THREE.LineBasicMaterial({
            color: abstainedRef.current ? 0xfbbf24 : 0x34d399,
            transparent: true,
            opacity: 0.9,
          });
          beamsGroup.add(new THREE.Line(beamGeom, beamMat));
        });
      }

      for (const item of nodeMeshes) {
        const mat = item.mesh.material as THREE.MeshStandardMaterial;
        const isHit = hSet.has(item.node.id);
        const matchesDoc = !fDoc || item.node.doc_id === fDoc;

        if (isHit) {
          mat.emissive.setHex(abstainedRef.current ? 0xfbbf24 : 0x34d399);
          mat.emissiveIntensity = 1.9 + Math.sin(t * 6.0) * 0.4;
          mat.opacity = 1.0;
          item.mesh.scale.setScalar(item.baseScale * (1.75 + Math.sin(t * 5.0) * 0.14));
        } else {
          mat.emissive.copy(item.baseColor);
          mat.emissiveIntensity = item.node.type === "document" ? 0.55 : 0.25;
          mat.opacity = matchesDoc ? (item.node.type === "document" ? 0.9 : 0.65) : 0.1;
          item.mesh.scale.setScalar(item.baseScale);
        }

        if (item.node.chunk_type === "table") {
          item.mesh.rotation.y = t * 0.6;
          item.mesh.rotation.x = t * 0.4;
        }
      }

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      renderer.domElement.removeEventListener("click", onClick);
      renderer.domElement.removeEventListener("wheel", onWheel);
      window.removeEventListener("resize", onResize);
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [graph, interactive]);

  return (
    <div ref={containerRef} className={`relative w-full h-full select-none ${className}`}>
      {hovered && interactive && (
        <div
          className="pointer-events-none absolute z-30 rounded-lg border border-cyan-400/35 bg-slate-950/90 px-3 py-1.5 shadow-xl backdrop-blur-md"
          style={{ left: hovered.x + 14, top: hovered.y - 10 }}
        >
          <div className="text-xs font-semibold text-cyan-100">{hovered.label}</div>
          <div className="text-[10px] font-mono text-slate-400">{hovered.sub}</div>
        </div>
      )}
    </div>
  );
};
