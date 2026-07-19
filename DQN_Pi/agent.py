import random
import numpy as np
import torch
from network import MarioCNN
import torch.optim as optim

class MarioAgent:
    def __init__(self, input_dim, action_dim):
        self.action_dim = action_dim

        self.exploration_rate = 1.0
        self.exploration_rate_decay = 0.999999
        self.exploration_rate_min = 0.1

        # Gerät festlegen (Mac MPS oder CPU)
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        self.net = MarioCNN(input_dim, action_dim).to(self.device)

        self.target_net = MarioCNN(input_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.net.state_dict())

        self.target_net.eval()

        self.gamma = 0.9
        self.loss_fn = torch.nn.MSELoss()

        self.optimizer = optim.Adam(self.net.parameters(), lr=0.00025)





    def act(self, state):
        if random.random() < self.exploration_rate:
            action = random.randint(0, self.action_dim - 1)

        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action_values = self.net(state_tensor)

            action = torch.argmax(action_values, dim=1).item()

        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)

        return action
    
    def synch_target_network(self):
        self.target_net.load_state_dict(self.net.state_dict())

    def learn(self, memory, batch_size):
        if len(memory) < batch_size:
            return
        
        batch = memory.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)

        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)

        dones = torch.FloatTensor(dones).to(self.device) 

        q_values = self.net(states)
        current_q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

        loss = self.loss_fn(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()




    
