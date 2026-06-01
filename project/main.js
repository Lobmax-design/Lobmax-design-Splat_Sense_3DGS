import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.158/build/three.module.js";
import { Viewer } from "https://cdn.jsdelivr.net/npm/gaussian-splats-3d/build/gaussian-splats-3d.module.js";

let viewer;
let lastSelectedID = null;

async function init() {
    try {
        // 1. Setup the viewer with canvas element
        const canvas = document.getElementById('canvas');
        const statusEl = document.getElementById('status');
        
        statusEl.textContent = 'Initializing viewer...';
        console.log("Initializing Viewer...");
        
        viewer = new Viewer({
            cameraUp: [0, -1, 0],
            initialCameraPosition: [0, 0, 5],
            initialCameraLookAt: [0, 0, 0],
            backgroundColor: [0.05, 0.05, 0.05],
            canvas: canvas
        });

        console.log("Viewer created, loading point cloud (52MB)...");
        statusEl.textContent = 'Loading point cloud (52MB)... This may take a moment';

        // 2. Load the scene with AUTO-CENTERING enabled
        // The second parameter 'true' tells the viewer to focus the camera on the object
        const loadPromise = viewer.addSplatScenes([
            {
                path: 'point_cloud.ply',
            }
        ], true); 

        // Set timeout for loading
        const timeoutPromise = new Promise((_, reject) => 
            setTimeout(() => reject(new Error("Loading timeout after 2 minutes")), 120000)
        );

        await Promise.race([loadPromise, timeoutPromise]);

        console.log("Splat loaded and camera auto-centered!");
        statusEl.textContent = 'Point cloud loaded successfully!';

        viewer.start();
        setupHoverPicking();
    } catch (error) {
        console.error("Error loading point cloud:", error);
        document.getElementById('status').textContent = 'Error: ' + error.message;
    }
}

function setupHoverPicking() {
    window.addEventListener("mousemove", (event) => {
        const rect = viewer.renderer.domElement.getBoundingClientRect();
        const mouse = new THREE.Vector2(
            ((event.clientX - rect.left) / rect.width) * 2 - 1,
            -((event.clientY - rect.top) / rect.height) * 2 + 1
        );

        // Perform the pick
        const result = viewer.pick(mouse); 

        if (result) {
            // Since the PLY is one big cloud, we use sceneIndex to highlight it
            const targetID = result.objectId ?? result.sceneIndex;

            if (lastSelectedID !== targetID) {
                if (lastSelectedID !== null) viewer.resetObjectColor(lastSelectedID);
                
                // Highlight the object in bright red
                viewer.setObjectColor(targetID, [1.0, 0.2, 0.2]);
                lastSelectedID = targetID;
            }
        } else if (lastSelectedID !== null) {
            viewer.resetObjectColor(lastSelectedID);
            lastSelectedID = null;
        }
    });
}

init();