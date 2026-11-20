function r = ml_stream(cmd, arg)
% One MATLAB random stream for replay.m:
%   ml_stream('start', seed)   rng(seed)
%   ml_stream('u', n)          rand(n, 1)
%   ml_stream('n', n)          randn(n, 1)
% In MATLAB these are the built-in rng, rand and randn.  GNU Octave's rand and randn are other
% algorithms, so under Octave the stream is rebuilt from the Mersenne Twister state of rng(seed)
% (mt19937_seed<S>_state.txt: 624 words from numpy RandomState(S), then a 1): rand is two 32-bit words
% per double and randn is MATLAB's 256-layer Marsaglia-Tsang ziggurat on 2 words per try.
  persistent words pos zw zk zf
  r = [];
  if ~exist('OCTAVE_VERSION', 'builtin')
    switch cmd
      case 'start', rng(arg);
      case 'u', r = rand(arg, 1);
      case 'n', r = randn(arg, 1);
    end
    return
  end
  if isempty(zw), [zw, zk, zf] = tables(); end
  switch cmd
    case 'start'
      st = load(sprintf('mt19937_seed%d_state.txt', arg));
      words = mt_words(uint64(st(1:624)), 1200); pos = 0;
    case 'u'
      r = zeros(arg, 1);
      for j = 1:arg, [r(j), pos] = u53(words, pos); end
    case 'n'
      r = zeros(arg, 1);
      for j = 1:arg, [r(j), pos] = zig(words, pos, zw, zk, zf); end
  end
end

function [x, pos] = zig(words, pos, w, k, f)
  R = 3.6541528853610088;
  while true
    a = double(words(pos + 1)); b = double(words(pos + 2)); pos = pos + 2;
    layer = mod(floor(b / 2^24) + 1, 256) + 1;               % 1-based
    q = (floor(a / 8) * 2^24 + mod(b, 2^24)) - 2^52;
    x = q * w(layer);
    if abs(q) < k(layer), break; end
    if layer == 1                                             % tail
      while true
        [u1, pos] = u53(words, pos); [u2, pos] = u53(words, pos);
        xx = -log(u1) / R; yy = -log(u2);
        if yy + yy >= xx * xx, break; end
      end
      if q > 0, x = R + xx; else, x = -(R + xx); end
      break
    end
    [u, pos] = u53(words, pos);
    if f(layer) + u * (f(layer - 1) - f(layer)) < exp(-0.5 * x * x), break; end
  end
end

function [u, pos] = u53(words, pos)
  a = floor(double(words(pos + 1)) / 32); b = floor(double(words(pos + 2)) / 64); pos = pos + 2;
  u = (a * 67108864 + b) / 9007199254740992;
end

function [w, k, f] = tables()
  R = 3.6541528853610088; M = 2^52;
  v = R * exp(-R^2 / 2) + sqrt(pi / 2) * erfc(R / sqrt(2));
  w = zeros(1, 256); k = zeros(1, 256); f = zeros(1, 256);
  x1 = R;
  w(256) = x1 / M; f(256) = exp(-0.5 * x1 * x1);
  k(1) = floor(x1 * f(256) / v * M); w(1) = v / f(256) / M; f(1) = 1;
  for i = 255:-1:2
    x = sqrt(-2 * log(v / x1 + f(i + 1)));
    k(i + 1) = floor(x / x1 * M); w(i) = x / M; f(i) = exp(-0.5 * x * x);
    x1 = x;
  end
  k(2) = 0;
end

function out = mt_words(mt, nwords)
% tempered 32-bit outputs of MT19937 starting from the state mt (uint64 holding 32-bit words)
  N = 624; Mo = 397; MASK = uint64(4294967295);
  out = zeros(nwords, 1);
  got = 0;
  while got < nwords
    for i = 1:N
      i1 = mod(i, N) + 1; im = mod(i + Mo - 1, N) + 1;
      y = bitor(bitand(mt(i), uint64(2147483648)), bitand(mt(i1), uint64(2147483647)));
      nxt = bitxor(mt(im), bitshift(y, -1));
      if bitand(y, uint64(1)), nxt = bitxor(nxt, uint64(2567483615)); end
      mt(i) = nxt;
    end
    for i = 1:N
      y = mt(i);
      y = bitxor(y, bitshift(y, -11));
      y = bitxor(y, bitand(bitand(bitshift(y, 7), MASK), uint64(2636928640)));
      y = bitxor(y, bitand(bitand(bitshift(y, 15), MASK), uint64(4022730752)));
      y = bitxor(y, bitshift(y, -18));
      got = got + 1;
      if got > nwords, break; end
      out(got) = double(y);
    end
  end
end
