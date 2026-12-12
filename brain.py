import math, json, urllib.request, random

class SupabaseClient:
    def __init__(self, url, key):
        self.url, self.key = url.rstrip('/'), key
    def _request(self, method, endpoint, data=None):
        url = f"{self.url}/rest/v1/{endpoint}"
        headers = {'apikey': self.key, 'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json', 'Prefer': 'return=representation'}
        try:
            req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None, headers=headers, method=method)
            with urllib.request.urlopen(req) as response: return json.loads(response.read().decode())
        except: return None
    def save_brain(self, data, version):
        self._request('PATCH', 'brain_states?is_active=eq.true', {"is_active": False})
        self._request('POST', 'brain_states', {"version": version, "brain_data": data, "is_active": True})
    def load_brain(self):
        res = self._request('GET', 'brain_states?is_active=eq.true&order=version.desc&limit=1')
        return res[0] if res and len(res) > 0 else None

class Neuron:
    def __init__(self, num_inputs):
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(num_inputs)]
        self.bias = random.uniform(-0.5, 0.5)
    def fire(self, inputs):
        return max(0.0, sum(w * x for w, x in zip(self.weights, inputs)) + self.bias)

class Processor:
    def __init__(self, input_size, output_size, supabase=None):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden = [Neuron(input_size) for _ in range(6)]
        self.out_w = [[random.uniform(-0.5, 0.5) for _ in range(6)] for _ in range(output_size)]
        self.out_b = [0.0] * output_size
        self.lr = 0.15
        self.supabase = supabase
        self.version = 1

    def forward(self, inputs):
        h_outs = [n.fire(inputs) for n in self.hidden]
        logits = [sum(w * h for w, h in zip(self.out_w[o], h_outs)) + self.out_b[o] for o in range(self.output_size)]
        max_l = max(logits)
        exps = [math.exp(max(-50, min(50, z - max_l))) for z in logits]
        sum_exps = sum(exps)
        return [e / sum_exps for e in exps], h_outs

    def learn(self, inputs, target_idx):
        probs, h_outs = self.forward(inputs)
        grad_out = list(probs)
        grad_out[target_idx] -= 1.0
        for o in range(self.output_size):
            for i, h in enumerate(h_outs):
                self.out_w[o][i] -= self.lr * grad_out[o] * h
            self.out_b[o] -= self.lr * grad_out[o]
        for n_idx, n in enumerate(self.hidden):
            z = sum(w * x for w, x in zip(n.weights, inputs)) + n.bias
            h_deriv = 1.0 if z > 0 else 0.0
            hidden_err = sum(grad_out[o] * self.out_w[o][n_idx] for o in range(self.output_size)) * h_deriv
            for i, s in enumerate(inputs):
                n.weights[i] -= self.lr * hidden_err * s
            n.bias -= self.lr * hidden_err
        if probs[target_idx] < 0.4 and len(self.hidden) < 15:
            new_n = Neuron(self.input_size)
            self.hidden.append(new_n)
            for o in range(self.output_size):
                self.out_w[o].append(0.0)

    def sync(self):
        if not self.supabase: return
        data = {"input_size": self.input_size, "output_size": self.output_size,
                "hidden": [{"weights": n.weights, "bias": n.bias} for n in self.hidden],
                "out_w": self.out_w, "out_b": self.out_b, "version": self.version}
        self.supabase.save_brain(data, self.version)
        self.version += 1

    def load(self):
        if not self.supabase: return False
        try:
            res = self.supabase.load_brain()
            if res and res['brain_data']['input_size'] == self.input_size:
                data = res['brain_data']
                self.hidden = [Neuron(self.input_size) for _ in data['hidden']]
                for i, n_data in enumerate(data['hidden']):
                    self.hidden[i].weights = n_data['weights']
                    self.hidden[i].bias = n_data['bias']
                self.out_w = data['out_w']
                self.out_b = data['out_b']
                self.version = data['version'] + 1
                return True
        except: pass
        return False
