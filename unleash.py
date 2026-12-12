from beast_dnn import BeastProcessor, SupabaseClient
import random

print("🦍 UNLEASHING THE BEAST DNN...")
supabase = SupabaseClient("https://czfsnqidrmmsiprzaktx.supabase.co", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImN6ZnNucWlkcm1tc2lwcnpha3R4Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY5ODYzODAsImV4cCI6MjExMjU2MjM4MH0.4jBvhvRSd3iHg7OzL6u0TgPenhNzC_U1U4P3SCsrk_o")

# Beast mode: 3 inputs, 3 outputs
brain = BeastProcessor(input_size=3, output_size=3, supabase=supabase)
if brain.load():
    print(f"📥 Loaded Beast Brain v{brain.version-1}")
else:
    print("🆕 Spawning fresh Beast Brain")

wins = 0
for ep in range(500):
    state = [random.random() for _ in range(3)]
    best_idx = state.index(max(state))
    
    outputs, _ = brain.forward(state)
    action = outputs.index(max(outputs))
    if action == best_idx: wins += 1
    
    brain.learn(state, best_idx)
    
    if (ep + 1) % 100 == 0:
        acc = (wins / (ep + 1)) * 100
        print(f"Step {ep+1:4d} | Accuracy: {acc:5.1f}% | Neurons: {len(brain.hidden):2d} | Max: {brain.max_neurons}")

brain.sync()
print(f"\n✅ BEAST SYNCED TO CLOUD (v{brain.version})")
