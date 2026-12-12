import random
import math
import sys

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
        self.heading = 0  # 0=right, 1=down, 2=left, 3=up
        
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
        self.prev_dist = self._manhattan_dist()
        
        return self.get_state()
    
    def _manhattan_dist(self):
        return abs(self.goal_x - self.robot_x) + abs(self.goal_y - self.robot_y)
    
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
    
    def step(self, turn, speed):
        if self.done:
            return self.get_state(), 0, True
        
        if turn > 0.3:
            self.heading = (self.heading + 1) % 4
        elif turn < -0.3:
            self.heading = (self.heading - 1) % 4
        
        directions = [(1,0), (0,1), (-1,0), (0,-1)]
        dx, dy = directions[self.heading]
        moving = 1 if speed > 0.3 else 0
        
        new_x = self.robot_x + dx * moving
        new_y = self.robot_y + dy * moving
        
        reward = -0.05  # Small step penalty
        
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
            
            # BETTER REWARD SHAPING: Reward progress toward goal
            new_dist = self._manhattan_dist()
            progress = self.prev_dist - new_dist
            reward += progress * 1.0  # Strong reward for getting closer
            self.prev_dist = new_dist
            
            if self.robot_x == self.goal_x and self.robot_y == self.goal_y:
                reward = 100.0  # Big goal reward
                self.done = True
        
        self.steps += 1
        self.total_reward += reward
        
        if self.steps >= 80:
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

class PolicyNeuron:
    def __init__(self, num_inputs):
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(num_inputs)]
        self.bias = random.uniform(-0.5, 0.5)
    
    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return max(0.0, z)

class PolicyNetwork:
    def __init__(self, state_size=7):
        self.state_size = state_size
        self.hidden = [PolicyNeuron(state_size) for _ in range(6)]
        self.out_steering_w = [random.uniform(-0.5, 0.5) for _ in range(6)]
        self.out_throttle_w = [random.uniform(-0.5, 0.5) for _ in range(6)]
        self.out_steering_b = 0.0
        self.out_throttle_b = 0.0
        self.saved_log_probs = []
    
    def forward(self, state):
        h_outs = [n.fire(state) for n in self.hidden]
        steering_z = sum(w * h for w, h in zip(self.out_steering_w, h_outs)) + self.out_steering_b
        throttle_z = sum(w * h for w, h in zip(self.out_throttle_w, h_outs)) + self.out_throttle_b
        steering = math.tanh(steering_z)
        throttle = 1.0 / (1.0 + math.exp(-max(-10, min(10, throttle_z))))
        return [steering, throttle], h_outs
    
    def reinforce_update(self, episode_reward, lr=0.02):
        scale = episode_reward / 5.0
        
        for (state, action, h_outs) in self.saved_log_probs:
            steering, throttle = action
            steer_deriv = 1.0 - steering * steering
            for i, h in enumerate(h_outs):
                self.out_steering_w[i] += lr * scale * steer_deriv * h * (1.0 if steering > 0 else -1.0)
            self.out_steering_b += lr * scale * steer_deriv * (1.0 if steering > 0 else -1.0)
            
            thr_deriv = throttle * (1.0 - throttle)
            for i, h in enumerate(h_outs):
                self.out_throttle_w[i] += lr * scale * thr_deriv * h * (1.0 if throttle > 0.5 else -1.0)
            self.out_throttle_b += lr * scale * thr_deriv * (1.0 if throttle > 0.5 else -1.0)
            
            for n_idx, n in enumerate(self.hidden):
                h_deriv = 1.0 if sum(w*x for w,x in zip(n.weights, state)) + n.bias > 0 else 0.0
                hidden_err = (self.out_steering_w[n_idx] * steer_deriv + self.out_throttle_w[n_idx] * thr_deriv) * scale * h_deriv
                for i, s in enumerate(state):
                    n.weights[i] += lr * hidden_err * s
                n.bias += lr * hidden_err
        
        self.saved_log_probs = []

class RobotAgent:
    def __init__(self):
        self.brain = PolicyNetwork(state_size=7)
        self.episode_rewards = []
        self.best_reward = -999
        self.goals_reached = 0
    
    def choose_action(self, state, exploration=0.3):
        (steering, throttle), h_outs = self.brain.forward(state)
        steering += random.uniform(-exploration, exploration)
        throttle += random.uniform(-exploration/2, exploration/2)
        steering = max(-1.0, min(1.0, steering))
        throttle = max(0.0, min(1.0, throttle))
        self.brain.saved_log_probs.append((state, (steering, throttle), h_outs))
        return steering, throttle
    
    def finish_episode(self, total_reward, reached_goal):
        self.episode_rewards.append(total_reward)
        self.brain.reinforce_update(total_reward, lr=0.02)
        if reached_goal:
            self.goals_reached += 1
        if total_reward > self.best_reward:
            self.best_reward = total_reward

def main():
    print("\033[95m" + "="*60)
    print("🤖 RoboDNN v2.0 - Curriculum Learning Edition")
    print("   Architect: Harun | Algorithm: REINFORCE + Curriculum")
    print("="*60 + "\033[0m\n")
    
    agent = RobotAgent()
    
    # CURRICULUM: Start easy, get harder
    curriculum = [
        (8, 3, 50),   # 8x8 grid, 3 obstacles, 50 episodes
        (8, 6, 50),   # 8x8 grid, 6 obstacles, 50 episodes
        (10, 8, 50),  # 10x10 grid, 8 obstacles, 50 episodes
    ]
    
    total_episodes = 0
    for level, (size, obstacles, episodes) in enumerate(curriculum):
        print(f"\n📚 CURRICULUM LEVEL {level+1}: {size}x{size} grid, {obstacles} obstacles")
        print("-" * 60)
        
        env = GridWorld(size=size, num_obstacles=obstacles)
        recent_rewards = []
        
        for episode in range(episodes):
            total_episodes += 1
            state = env.reset()
            
            # Exploration stays high for longer
            exploration = max(0.15, 0.6 - total_episodes * 0.002)
            
            while not env.done:
                steering, throttle = agent.choose_action(state, exploration)
                next_state, reward, done = env.step(steering, throttle)
                state = next_state
            
            reached_goal = (env.robot_x == env.goal_x and env.robot_y == env.goal_y)
            agent.finish_episode(env.total_reward, reached_goal)
            recent_rewards.append(env.total_reward)
            if len(recent_rewards) > 10:
                recent_rewards.pop(0)
            
            avg_recent = sum(recent_rewards) / len(recent_rewards)
            status = "🎯 GOAL!" if reached_goal else ("💥 CRASH" if env.crashed else "⏱️ TIMEOUT")
            
            print(f"Ep {total_episodes:3d} | Reward: {env.total_reward:7.1f} | Steps: {env.steps:2d} | {status:8s} | Avg(10): {avg_recent:7.1f}")
            
            if total_episodes % 15 == 0 or reached_goal:
                print(env.render())
                print()
    
    print("\033[95m" + "="*60)
    print("🏁 CURRICULUM COMPLETE")
    print("="*60 + "\033[0m")
    print(f"📈 Best Episode Reward: {agent.best_reward:.1f}")
    print(f"🎯 Goals Reached:      {agent.goals_reached} / {total_episodes}")
    print(f"🧠 Brain Size:         {len(agent.brain.hidden)} hidden neurons")
    
    if agent.goals_reached > 5:
        print("\n\033[92m✅ SUCCESS: Robot learned to navigate obstacles!\033[0m")
    else:
        print("\n\033[93m⚠️  Robot needs more training. Try increasing episodes.\033[0m")

if __name__ == "__main__":
    main()
