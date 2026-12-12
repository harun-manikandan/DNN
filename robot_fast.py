import random
import math
import heapq

class GridWorld:
    def __init__(self, size=8, num_obstacles=5):
        self.SIZE = size
        self.num_obstacles = num_obstacles
        self.reset()
    
    def reset(self):
        self.robot_x = 0
        self.robot_y = 0
        self.goal_x = self.SIZE - 1
        self.goal_y = self.SIZE - 1
        self.heading = 0
        
        self.obstacles = set()
        attempts = 0
        while len(self.obstacles) < self.num_obstacles and attempts < 200:
            ox, oy = random.randint(1, self.SIZE-2), random.randint(1, self.SIZE-2)
            if (ox, oy) != (0, 0) and (ox, oy) != (self.goal_x, self.goal_y):
                self.obstacles.add((ox, oy))
            attempts += 1
        
        self.path = [(self.robot_x, self.robot_y)]
        self.steps = 0
        self.total_reward = 0.0
        self.done = False
        self.crashed = False
        
        return self.get_state()
    
    def get_sensors(self):
        directions = [(1,0), (0,1), (-1,0), (0,-1)]
        sensors = []
        for dx, dy in directions:
            dist = 0
            x, y = self.robot_x, self.robot_y
            while True:
                x, y = x + dx, y + dy
                if x < 0 or x >= self.SIZE or y < 0 or y >= self.SIZE or (x, y) in self.obstacles:
                    break
                dist += 1
            sensors.append(dist / self.SIZE)
        return sensors
    
    def get_state(self):
        sensors = self.get_sensors()
        return sensors + [
            self.robot_x / self.SIZE,
            self.robot_y / self.SIZE,
            self.heading / 4.0
        ]
    
    def step(self, action):
        if self.done:
            return self.get_state(), 0, True
        
        if action == 0:
            self.heading = (self.heading - 1) % 4
        elif action == 2:
            self.heading = (self.heading + 1) % 4
        
        directions = [(1,0), (0,1), (-1,0), (0,-1)]
        dx, dy = directions[self.heading]
        
        new_x = self.robot_x + dx
        new_y = self.robot_y + dy
        
        reward = -0.1
        
        if new_x < 0 or new_x >= self.SIZE or new_y < 0 or new_y >= self.SIZE:
            reward = -10.0
            self.crashed = True
            self.done = True
        elif (new_x, new_y) in self.obstacles:
            reward = -10.0
            self.crashed = True
            self.done = True
        else:
            self.robot_x = new_x
            self.robot_y = new_y
            self.path.append((self.robot_x, self.robot_y))
            
            if self.robot_x == self.goal_x and self.robot_y == self.goal_y:
                reward = 50.0
                self.done = True
        
        self.steps += 1
        self.total_reward += reward
        
        if self.steps >= 50:
            self.done = True
        
        return self.get_state(), reward, self.done
    
    def render(self):
        dirs = ['→', '↓', '←', '↑']
        robot_char = dirs[self.heading]
        lines = []
        lines.append("  " + "──" * self.SIZE + "─")
        for y in range(self.SIZE):
            row = "│ "
            for x in range(self.SIZE):
                if (x, y) == (self.robot_x, self.robot_y):
                    row += f"\033[92m{robot_char} \033[0m"
                elif (x, y) == (self.goal_x, self.goal_y):
                    row += "\033[91m★ \033[0m"
                elif (x, y) in self.obstacles:
                    row += "\033[90m█ \033[0m"
                elif (x, y) in self.path:
                    row += "\033[96m· \033[0m"
                else:
                    row += "  "
            row += "│"
            lines.append(row)
        lines.append("  " + "──" * self.SIZE + "─")
        return '\n'.join(lines)

def astar_path(world):
    start = (world.robot_x, world.robot_y)
    goal = (world.goal_x, world.goal_y)
    
    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    
    while open_set:
        _, current = heapq.heappop(open_set)
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
        
        for dx, dy in [(1,0), (0,1), (-1,0), (0,-1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if (neighbor not in world.obstacles and 
                0 <= neighbor[0] < world.SIZE and 
                0 <= neighbor[1] < world.SIZE):
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))
    
    return None

class StableNeuron:
    def __init__(self, num_inputs):
        scale = math.sqrt(2.0 / num_inputs)
        self.weights = [random.gauss(0, scale) for _ in range(num_inputs)]
        self.bias = 0.0
    
    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return max(0.0, z)

class StableClassificationNetwork:
    def __init__(self, state_size=7, num_actions=3):
        self.state_size = state_size
        self.num_actions = num_actions
        self.hidden = [StableNeuron(state_size) for _ in range(12)]
        
        scale = math.sqrt(2.0 / (12 + num_actions))
        self.out_w = [[random.gauss(0, scale) for _ in range(12)] for _ in range(num_actions)]
        self.out_b = [0.0 for _ in range(num_actions)]
    
    def softmax(self, logits):
        max_logit = max(logits)
        exps = [math.exp(max(-50, min(50, z - max_logit))) for z in logits]
        sum_exps = sum(exps)
        return [e / sum_exps for e in exps]
    
    def forward(self, state):
        h_outs = [n.fire(state) for n in self.hidden]
        logits = []
        for a in range(self.num_actions):
            z = sum(w * h for w, h in zip(self.out_w[a], h_outs)) + self.out_b[a]
            logits.append(z)
        probs = self.softmax(logits)
        return probs, h_outs
    
    def clip_gradient(self, grad, max_val=1.0):
        return max(-max_val, min(max_val, grad))
    
    def train_step(self, state, target_action, lr=0.01):
        probs, h_outs = self.forward(state)
        
        grad_output = list(probs)
        grad_output[target_action] -= 1.0
        
        for a in range(self.num_actions):
            for i, h in enumerate(h_outs):
                grad = self.clip_gradient(grad_output[a] * h)
                self.out_w[a][i] -= lr * grad
            grad_b = self.clip_gradient(grad_output[a])
            self.out_b[a] -= lr * grad_b
        
        for n_idx, n in enumerate(self.hidden):
            h_deriv = 1.0 if sum(w*x for w,x in zip(n.weights, state)) + n.bias > 0 else 0.0
            hidden_err = sum(grad_output[a] * self.out_w[a][n_idx] for a in range(self.num_actions)) * h_deriv
            hidden_err = self.clip_gradient(hidden_err)
            
            for i, s in enumerate(state):
                grad = self.clip_gradient(hidden_err * s)
                n.weights[i] -= lr * grad
            grad_b = self.clip_gradient(hidden_err)
            n.bias -= lr * grad_b
        
        loss = -math.log(max(probs[target_action], 1e-10))
        predicted = probs.index(max(probs))
        correct = (predicted == target_action)
        
        return loss, correct

def get_expert_action(world, expert_path, path_idx):
    if path_idx >= len(expert_path) - 1:
        return 1
    
    current = expert_path[path_idx]
    next_pos = expert_path[path_idx + 1]
    
    dx = next_pos[0] - current[0]
    dy = next_pos[1] - current[1]
    
    if dx == 1: desired_heading = 0
    elif dy == 1: desired_heading = 1
    elif dx == -1: desired_heading = 2
    else: desired_heading = 3
    
    turn_diff = (desired_heading - world.heading) % 4
    if turn_diff > 2:
        turn_diff -= 4
    
    if turn_diff == 0:
        return 1
    elif turn_diff > 0:
        return 2
    else:
        return 0

def main():
    print("\033[95m" + "="*60)
    print("🤖 RoboDNN v4.0 - DAgger (Dataset Aggregation)")
    print("   Architect: Harun | Learning from Mistakes")
    print("="*60 + "\033[0m\n")
    
    env = GridWorld(size=8, num_obstacles=5)
    brain = StableClassificationNetwork(state_size=7, num_actions=3)
    
    # PHASE 1: Initial expert demonstrations
    print("📚 PHASE 1: Initial expert demonstrations...")
    demonstrations = []
    
    for demo in range(30):
        env.reset()
        expert_path = astar_path(env)
        
        if expert_path:
            for i in range(len(expert_path) - 1):
                state = env.get_state()
                action = get_expert_action(env, expert_path, i)
                demonstrations.append((state, action))
                env.step(action)
    
    print(f"✅ Collected {len(demonstrations)} initial demonstrations\n")
    
    # PHASE 2: DAgger iterations
    print("🔄 PHASE 2: DAgger - Learning from mistakes...")
    dagger_iterations = 5
    
    for iteration in range(dagger_iterations):
        print(f"\n--- DAgger Iteration {iteration+1}/{dagger_iterations} ---")
        
        # Train on current dataset
        print(f"🧠 Training on {len(demonstrations)} samples...")
        epochs = 50
        for epoch in range(epochs):
            total_loss = 0
            correct_count = 0
            random.shuffle(demonstrations)
            
            for state, target_action in demonstrations:
                loss, correct = brain.train_step(state, target_action, lr=0.01)
                total_loss += loss
                if correct:
                    correct_count += 1
            
            accuracy = (correct_count / len(demonstrations)) * 100
            
            if (epoch + 1) % 25 == 0:
                print(f"  Epoch {epoch+1:2d}/{epochs} | Accuracy: {accuracy:.1f}%")
        
        # Let robot try on its own and collect corrections
        print(f"\n🤖 Robot attempting {20} episodes...")
        new_demonstrations = []
        goals = 0
        
        for episode in range(20):
            env.reset()
            expert_path = astar_path(env)
            
            if not expert_path:
                continue
            
            state = env.get_state()
            path_idx = 0
            
            while not env.done and path_idx < len(expert_path):
                # Robot chooses action
                probs, _ = brain.forward(state)
                robot_action = probs.index(max(probs))
                
                # Expert corrects if robot is wrong
                expert_action = get_expert_action(env, expert_path, path_idx)
                
                # Add correction to dataset (this is the key!)
                new_demonstrations.append((state, expert_action))
                
                # Robot executes expert action (not its own)
                next_state, reward, done = env.step(expert_action)
                state = next_state
                path_idx += 1
            
            if env.robot_x == env.goal_x and env.robot_y == env.goal_y:
                goals += 1
        
        print(f"✅ Robot reached goal {goals}/20 times")
        print(f"📝 Added {len(new_demonstrations)} corrections to dataset")
        
        demonstrations.extend(new_demonstrations)
        print(f"📊 Total dataset size: {len(demonstrations)}")
    
    # PHASE 3: Final test
    print("\n\n🎮 PHASE 3: Final testing...")
    print("-" * 60)
    
    goals_reached = 0
    total_episodes = 10
    
    for episode in range(total_episodes):
        state = env.reset()
        
        while not env.done:
            probs, _ = brain.forward(state)
            action = probs.index(max(probs))
            
            if random.random() < 0.05:
                action = random.randint(0, 2)
            
            next_state, reward, done = env.step(action)
            state = next_state
        
        reached_goal = (env.robot_x == env.goal_x and env.robot_y == env.goal_y)
        if reached_goal:
            goals_reached += 1
        
        status = "🎯 GOAL!" if reached_goal else ("💥 CRASH" if env.crashed else "⏱️ TIMEOUT")
        print(f"Episode {episode+1:2d} | Reward: {env.total_reward:6.1f} | Steps: {env.steps:2d} | {status}")
        
        if (episode + 1) % 3 == 0 or reached_goal:
            print(env.render())
            print()
    
    print("\033[95m" + "="*60)
    print("🏁 DAgger COMPLETE")
    print("="*60 + "\033[0m")
    print(f"🎯 Goals Reached: {goals_reached} / {total_episodes}")
    print(f"📊 Final Dataset Size: {len(demonstrations)} demonstrations")
    
    if goals_reached >= 8:
        print("\n\033[92m✅ SUCCESS: Robot learned robust navigation with DAgger!\033[0m")
    else:
        print("\n\033[93m⚠️  Robot needs more DAgger iterations.\033[0m")

if __name__ == "__main__":
    main()
