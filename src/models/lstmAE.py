from torch import nn
import torch

class LSTM_AE(nn.Module):
    def __init__(self, hidden=256, dim=32):
        super(LSTM_AE, self).__init__()

        self.lstm_enc = nn.LSTM(2, hidden, 2, batch_first = True)
        self.lstm_dec = nn.LSTM(hidden, hidden, 2, batch_first = True)
        self.linear_enc = nn.Linear(hidden, dim)
        self.linear_dec = nn.Linear(dim, hidden)
        self.linear = nn.Linear(hidden, 2)
        self.act = nn.Sigmoid()

    def forward(self, x):
        #print(x[10,:])
        _, (h_n, _) = self.lstm_enc(x)
        h = self.linear_enc(h_n[-1,:,:])
        h = self.act(h)
        # w_0 = (torch.arange(144)/143).to(h.device)
        # w_1 = (torch.arange(143,-1,step=-1)/143).to(h.device)
        # h = h.unsqueeze(2).repeat(1,1,144,1)
        # h = h[0,:]*w_0.reshape(1,144,1)+h[1,:]*w_1.reshape(1,144,1)
        #print(h[10,:])
        h = self.linear_dec(h)
        x, (_, _) = self.lstm_dec(h.unsqueeze(1).repeat(1,144,1))
        x = self.linear(x)
        x = self.act(x)
        #print(x[10,:])
        return x
    
    def encode(self, x):
        _, (h_n, _) = self.lstm_enc(x)
        h = self.linear_enc(h_n[-1,:,:])
        h = self.act(h)
        return h
    
    def decode(self, h):
        h = self.linear_dec(h)
        x, (_, _) = self.lstm_dec(h.unsqueeze(1).repeat(1,144,1))
        x = self.linear(x)
        x = self.act(x)
        return x