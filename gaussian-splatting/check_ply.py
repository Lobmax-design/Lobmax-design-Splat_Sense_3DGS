from plyfile import PlyData

# Replace with the path to your trained model file
input_ply = r"D:\Gaus\High\output_30k_r4_safe\point_cloud\iteration_30000\point_cloud.ply"

try:
    print(f"Loading: {input_ply}")
    plydata = PlyData.read(input_ply)
    
    # Get the 'vertex' element which holds the points
    vertex = plydata['vertex']
    
    # Get list of all property names (columns)
    prop_names = [p.name for p in vertex.properties]
    
    # 1. Search for explicit Semantic Features (Custom name)
    semantic_custom = [n for n in prop_names if n.startswith('f_s_')]
    
    # 2. Search for packed Semantic Features (Standard 3DGS 'f_rest')
    # Standard 3DGS has 45 SH coefficients (f_rest_0 to f_rest_44).
    # Anything above index 44 is likely your semantic data.
    semantic_packed = [n for n in prop_names if n.startswith('f_rest_') and int(n.split('_')[-1]) >= 45]
    
    print("\n--- REPORT ---")
    print(f"Total Properties: {len(prop_names)}")
    
    if len(semantic_custom) > 0:
        print(f"✅ Found {len(semantic_custom)} explicit semantic features (f_s_0 ... f_s_{len(semantic_custom)-1})")
    elif len(semantic_packed) > 0:
        print(f"✅ Found {len(semantic_packed)} packed features (likely semantics) starting at f_rest_45")
    else:
        print("❌ NO semantic features found. Only standard geometry and color detected.")
        
except Exception as e:
    print(f"Error reading file: {e}")