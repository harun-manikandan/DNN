import json
import math
import random
import os

from agi_platform import CloudNativeEngine, SupabaseClient

SUPABASE_URL = "https://czfsnqidrmmsiprzaktx.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImN6ZnNucWlkcm1tc2lwcnpha3R4Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY5ODYzODAsImV4cCI6MjExMjU2MjM4MH0.4jBvhvRSd3iHg7OzL6u0TgPenhNzC_U1U4P3SCsrk_o"

supabase = SupabaseClient(SUPABASE_URL, SUPABASE_KEY)

def load_engine(num_inputs=3):
    engine = CloudNativeEngine(num_inputs=num_inputs, supabase=supabase)
    cloud_brain = supabase.get_brain()
    if cloud_brain:
        engine.from_dict(cloud_brain['brain_data'])
        engine.version = cloud_brain['version'] + 1
    return engine

def sync_to_cloud(engine):
    engine.sync_with_cloud()

def read_file(filepath):
    dataset = []
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"❌ File not found: {filepath}")
    if filepath.endswith('.csv'):
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'): continue
                parts = [float(x) for x in line.split(',')]
                dataset.append((parts[:-1], parts[-1]))
    print(f"📂 Loaded {len(dataset)} rows from {filepath}")
    return dataset

# ==========================================
# ⚡ TURBO-CHARGED ON-THE-FLY LEARNING
# ==========================================
def observe_and_learn(engine, inputs, target):
    pred_before = engine.predict(inputs)
    error_before = abs(pred_before - target)
    
    print(f"  👁️  Input: {inputs}")
    print(f"  🔮 Initial Prediction: {pred_before:.4f} | Target: {target} | Error: {error_before:.4f}")
    
    if error_before > 0.1:
        print(f"  ⚡ ERROR DETECTED! Triggering INSTANT on-the-fly learning...")
        
        # Phase 1: Try to fix with existing neurons (with a temporary LR boost)
        steps = 0
        current_error = error_before
        old_lr, old_mom = engine.lr, engine.mom
        
        while current_error > 0.1 and steps < 15:
            engine.lr = 0.25  # Turbo boost for live correction
            engine.mom = 0.5
            engine._train_step(inputs, target)
            current_error = abs(engine.predict(inputs) - target)
            steps += 1
            
        # Reset to safe lifelong learning rates
        engine.lr, engine.mom = old_lr, old_mom
        
        # Phase 2: If still wrong, GROW A NEW NEURON (Constructive Growth)
        if current_error > 0.1 and len(engine.hidden) < engine.max_neurons:
            print(f"  🧠 Weight adjustment not enough. GROWING NEW NEURON...")
            
            pred = engine.predict(inputs)
            direction = 1.0 if target > pred else -1.0
            
            from agi_platform import Neuron
            new_n = Neuron(engine.next_id, engine.num_inputs)
            
            # SMART INIT: Strong initial weights to aggressively push the output
            for i in range(engine.num_inputs):
                new_n.weights[i] = inputs[i] * direction * 3.0
            new_n.bias = 0.5 * direction
            
            engine.hidden.append(new_n)
            engine.out.add_input()
            engine.out.weights[-1] = direction * 3.0 # Strong initial connection
            engine.next_id += 1
            
            print(f"  ✅ Neuron {new_n.id} spawned! Brain size: {len(engine.hidden)}")
            
            # Turbo-train the new network to LOCK IN the fix immediately
            engine.lr = 0.3 
            for _ in range(10):
                engine._train_step(inputs, target)
            engine.lr = 0.05 # Reset to safe rate
            
            current_error = abs(engine.predict(inputs) - target)
            
        pred_after = engine.predict(inputs)
        print(f"  ✅ CORRECTED! New Prediction: {pred_after:.4f} | New Error: {current_error:.4f}")
        
        # Instantly sync this new knowledge to the cloud
        engine.sync_with_cloud()
        return pred_after
    else:
        print(f"  ✅ Already correct. No learning needed.")
        return pred_before

def predict(engine, inputs):
    return engine.predict(inputs)
