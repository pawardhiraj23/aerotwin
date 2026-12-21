import React, { useRef, useState, useMemo } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'

function TurbineBlade({ autoRotate, showWireframe, onHover, bladeColor, speed, bladeScale, temperature, exploded }) {
  const groupRef = useRef()
  const tipRef = useRef()
  const [clicked, setClicked] = useState(false)

  useFrame((state, delta) => {
    if (autoRotate) groupRef.current.rotation.y += delta * speed
    if (tipRef.current) tipRef.current.rotation.z = Math.sin(state.clock.elapsedTime * 2) * 0.02
  })

  const tempColor = temperature < 33 ? bladeColor : temperature < 66 ? '#f59e0b' : '#ef4444'
  const tempEmissive = temperature > 66 ? '#7f1d1d' : temperature > 33 ? '#78350f' : '#000000'

  // PROFESSIONAL AIRFOIL SHAPE - Khara Blade cha Aakar
  const bladeGeometry = useMemo(() => {
    const shape = new THREE.Shape()
    // Leading Edge - Gol pudhcha bhag
    shape.moveTo(-0.55, 0)
    shape.quadraticCurveTo(-0.65, 0.12, -0.35, 0.14)
    // Upper Surface - Var chi vakra bajoo
    shape.quadraticCurveTo(0.1, 0.16, 0.55, 0.06)
    // Trailing Edge - Barik magcha tok
    shape.quadraticCurveTo(0.68, 0.02, 0.60, -0.02)
    // Lower Surface - Khali sapat
    shape.quadraticCurveTo(0.1, -0.10, -0.35, -0.08)
    shape.quadraticCurveTo(-0.60, -0.06, -0.55, 0)

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 3.4,
      bevelEnabled: true,
      bevelThickness: 0.06,
      bevelSize: 0.06,
      bevelSegments: 4,
      steps: 20,
      curveSegments: 24,
    })
    // Blade ubha kar + Taper + Twist - Khali rund Var barik
    geo.translate(0, 0, -1.7)
    geo.rotateX(Math.PI / 2)
    // Taper - Var barik karaycha - pratyek vertex la
    const pos = geo.attributes.position
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i)
      const t = THREE.MathUtils.clamp((y + 1.7) / 3.4, 0, 1) // 0 Khali, 1 Var
      const scale = 1 - t * 0.62 // Var 62% barik
      const twist = t * 0.9 // Var 0.9 rad Twist
      const x = pos.getX(i) * scale
      const z = pos.getZ(i) * scale
      const cos = Math.cos(twist), sin = Math.sin(twist)
      pos.setX(i, x * cos - z * sin)
      pos.setZ(i, x * sin + z * cos)
    }
    geo.computeVertexNormals()
    return geo
  }, [])

  return (
    <group ref={groupRef} scale={exploded || clicked ? bladeScale * 1.3 : bladeScale}
      onClick={() => setClicked(!clicked)}
      onPointerOver={() => onHover(true)}
      onPointerOut={() => onHover(false)}>

      {/* HUB - Root */}
      <mesh position={[0, -0.55, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.38, 0.5, 0.7, 32]} />
        <meshStandardMaterial color="#1e293b" metalness={0.9} roughness={0.25} wireframe={showWireframe} />
      </mesh>
      <mesh position={[0, -0.05, 0]} castShadow>
        <cylinderGeometry args={[0.28, 0.38, 0.4, 32]} />
        <meshStandardMaterial color="#475569" metalness={0.85} roughness={0.3} wireframe={showWireframe} />
      </mesh>

      {/* MAIN BLADE - PROFESSIONAL AIRFOIL */}
      <mesh geometry={bladeGeometry} position={[0, 1.7, 0]} castShadow receiveShadow>
        <meshStandardMaterial color={tempColor} emissive={tempEmissive} emissiveIntensity={0.25} metalness={0.55} roughness={0.18} wireframe={showWireframe} side={THREE.DoubleSide} />
      </mesh>

      {/* COOLING HOLES - Blade var chote chote khadde */}
      {[0.6, 1.2, 1.8, 2.4].map((y, i) => (
        <mesh key={i} position={[0.18, y, 0.12]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.045, 0.045, 0.02, 12]} />
          <meshStandardMaterial color="#0f172a" metalness={0.2} roughness={0.8} />
        </mesh>
      ))}

      {/* TIP CAP - Var cha Cover */}
      <mesh ref={tipRef} position={[0, 3.55, 0]}>
        <boxGeometry args={[0.28, 0.12, 0.1]} />
        <meshStandardMaterial color="#f59e0b" metalness={0.7} roughness={0.3} />
      </mesh>

      {/* SHAFT - Khali Danda */}
      <mesh position={[0, -1.35, 0]}>
        <cylinderGeometry args={[0.16, 0.16, 1.2, 20]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.95} roughness={0.15} />
      </mesh>
    </group>
  )
}
export default TurbineBlade 