from brain import Processor, SupabaseClient
import random

supabase = SupabaseClient("https://czfsnqidrmmsiprzaktx.supabase.co", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImN6ZnNucWlkcm1tc2lwcnpha3R4Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY5ODYzODAsImV4cCI6MjExMjU2MjM4MH0.4jBvhvRSd3iHg7OzL6u0TgPenhNzC_U1U4P3SCsrk_o")
brain = Processor(input_size=3, output_size=3, supabase=supabase)
brain.load()

wins = 0
for ep in range(100):
    state = [random.random() for _ in range(3)]
    best_idx = state.index(max(state))
    outputs, _ = brain.forward(state)
    action = outputs.index(max(outputs))
    if action == best_idx: wins += 1
    brain.learn(state, best_idx)
    print(f"{ep+1},{(wins/(ep+1))*100:.1f},{len(brain.hidden)}")

brain.sync()
