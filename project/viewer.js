import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.158/build/three.module.js";
import { Viewer } from "https://cdn.jsdelivr.net/npm/gaussian-splats-3d/build/gaussian-splats-3d.module.js";

let viewer;
let scene, camera, renderer;
let fpsCounter = 0;
let lastTime = Date.now();

async function init() {
    try {
        const canvas = document.getElementById('canvas');
        const statusEl = document.getElementById('status');
        
        statusEl.textContent = 'Initializing viewer...';
        console.log("Initializing Viewer...");
        
        // Create the Gaussian Splat viewer
        viewer = new Viewer({
            cameraUp: [0, -1, 0],
            initialCameraPosition: [0, 0, 15],
            initialCameraLookAt: [0, 0, 0],
            backgroundColor: [0.05, 0.05, 0.05],
            canvas: canvas
        });

        console.log("Viewer created, loading point cloud...");
        statusEl.textContent = 'Loading point cloud...';

        // Load the point cloud
        await viewer.addSplatScenes([
            {
                path: 'point_cloud.ply',
            }
        ], true);

        console.log("Point cloud loaded successfully!");
        statusEl.textContent = 'Point cloud loaded - Ready';
        document.getElementById('loadStatus').textContent = 'Ready';
        document.getElementById('pointCount').textContent = '200,765';

        viewer.start();
        setupControls();
        setupFPSCounter();

    } catch (error) {
        console.error("Error loading point cloud:", error);
        document.getElementById('status').textContent = 'Error: ' + error.message;
        document.getElementById('loadStatus').textContent = 'Error loading file';
    }
}

function setupControls() {
    // Transform controls
    document.getElementById('posX').addEventListener('input', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.position.x = parseFloat(e.target.value);
        }
    });

    document.getElementById('posY').addEventListener('input', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.position.y = parseFloat(e.target.value);
        }
    });

    document.getElementById('posZ').addEventListener('input', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.position.z = parseFloat(e.target.value);
        }
    });

    document.getElementById('rotX').addEventListener('input', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.rotation.x = (parseFloat(e.target.value) * Math.PI) / 180;
        }
    });

    document.getElementById('rotY').addEventListener('input', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.rotation.y = (parseFloat(e.target.value) * Math.PI) / 180;
        }
    });

    document.getElementById('rotZ').addEventListener('input', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.rotation.z = (parseFloat(e.target.value) * Math.PI) / 180;
        }
    });

    document.getElementById('scale').addEventListener('input', (e) => {
        const scaleValue = parseFloat(e.target.value);
        document.getElementById('scaleValue').textContent = scaleValue.toFixed(1);
        if (viewer && viewer.scene) {
            viewer.scene.scale.set(scaleValue, scaleValue, scaleValue);
        }
    });

    document.getElementById('wireframe').addEventListener('change', (e) => {
        if (viewer && viewer.scene) {
            viewer.scene.traverse((child) => {
                if (child.material) {
                    child.material.wireframe = e.target.checked;
                }
            });
        }
    });
}

function resetTransform() {
    document.getElementById('posX').value = 0;
    document.getElementById('posY').value = 0;
    document.getElementById('posZ').value = 0;
    document.getElementById('rotX').value = 0;
    document.getElementById('rotY').value = 0;
    document.getElementById('rotZ').value = 0;
    document.getElementById('scale').value = 1;
    document.getElementById('scaleValue').textContent = '1.0';

    if (viewer && viewer.scene) {
        viewer.scene.position.set(0, 0, 0);
        viewer.scene.rotation.set(0, 0, 0);
        viewer.scene.scale.set(1, 1, 1);
    }
}

function resetCamera() {
    if (viewer && viewer.renderer && viewer.renderer.camera) {
        viewer.renderer.camera.position.set(0, 0, 15);
        viewer.renderer.camera.lookAt(0, 0, 0);
    }
}

function setupFPSCounter() {
    setInterval(() => {
        const now = Date.now();
        const deltaTime = (now - lastTime) / 1000;
        lastTime = now;
        
        fpsCounter++;
        
        if (fpsCounter % 30 === 0) {
            const fps = Math.round(1 / deltaTime);
            document.getElementById('fps').textContent = fps;
        }
    }, 16);

    // Update camera position display
    setInterval(() => {
        if (viewer && viewer.renderer && viewer.renderer.camera) {
            const pos = viewer.renderer.camera.position;
            document.getElementById('cameraPos').textContent = 
                `${pos.x.toFixed(1)}, ${pos.y.toFixed(1)}, ${pos.z.toFixed(1)}`;
        }
    }, 500);
}

// Initialize when page loads
window.addEventListener('DOMContentLoaded', init);
