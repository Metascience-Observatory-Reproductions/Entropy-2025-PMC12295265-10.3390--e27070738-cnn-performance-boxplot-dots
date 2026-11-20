% Regenerate the plotted dots of Figure 20 (panels a-d) with MATLAB's rng(seed); rand; randn and compare
% them with figure_points.csv (the dots read off page 17 of the article PDF, see extract_points.py).
% The stream comes from ml_stream.m: MATLAB's own rng/rand/randn in MATLAB, a rebuilt copy of them in
% GNU Octave (see the header of ml_stream.m).  Run:  octave --no-gui --quiet replay.m
% The last line printed reads "N of N plotted dots reproduced ...".

TOL_PT = 0.04;                       % allowed difference in y position, in PDF points
PANELS  = {'(a) Accuracy', '(b) Precision', '(c) Recall', '(d) F1'};
METHODS = {'Bispectrum', 'STFT', 'CWT', 'SDP', 'Imposed Method'};
seed = [2 8 12 12];
bisp = [0.930 0.030 0.938 0.010 0.945 0.005; 0.935 0.030 0.943 0.010 0.950 0.005; 0.927 0.030 0.932 0.010 0.938 0.005; 0.933 0.030 0.938 0.010 0.942 0.005];
ms = zeros(4, 2, 4);                 % [mean sd] of STFT, CWT, SDP, Imposed Method, per panel
ms(:,:,1) = [0.900 0.0020; 0.895 0.0017; 0.902 0.0040; 0.968 0.0015];
ms(:,:,2) = [0.894 0.0020; 0.870 0.0020; 0.898 0.0030; 0.964 0.0019];
ms(:,:,3) = [0.915 0.0020; 0.925 0.0020; 0.924 0.0030; 0.972 0.0016];
ms(:,:,4) = [0.903 0.0020; 0.896 0.0020; 0.910 0.0030; 0.968 0.0015];
drop = cell(4, 4);                   % draws of randn(50 + numel(drop)) that no dot shows (1-based)
drop{1,1} = 9;  drop{2,3} = 50;  drop{3,1} = [25 42 46];

% ---- the generator: every panel is one stream
gen = cell(4, 5);
for p = 1:4
  ml_stream('start', seed(p));
  b = bisp(p, :);
  gen{p,1} = [b(1) + b(2) * ml_stream('u', 10); b(3) + b(4) * ml_stream('u', 30); b(5) + b(6) * ml_stream('u', 10)];
  for m = 1:4
    z = ml_stream('n', 50 + numel(drop{p,m}));
    z(drop{p,m}) = [];
    gen{p,m+1} = ms(m,1,p) + ms(m,2,p) * z;
  end
end

% ---- the published dots
fid = fopen('figure_points.csv'); fgetl(fid);
pub = cell(4, 5); ypt = cell(4, 5);
while true
  line = fgetl(fid);
  if ~ischar(line), break; end
  f = strsplit(line, ',');
  p = find(strcmp(PANELS, f{1})); m = find(strcmp(METHODS, f{2}));
  pub{p,m}(end+1,1) = str2double(f{6}); ypt{p,m}(end+1,1) = str2double(f{5});
end
fclose(fid);

n_ok = 0; n = 0; worst = 0;
for p = 1:4
  v = vertcat(pub{p,:}); y = vertcat(ypt{p,:});
  c = polyfit(v, y, 1); pt_per_unit = abs(c(1));
  for m = 1:5
    d = abs(pub{p,m} - gen{p,m}) * pt_per_unit;
    n_ok = n_ok + sum(d <= TOL_PT); n = n + numel(d); worst = max(worst, max(d));
  end
end
printf('largest difference %.4f pt (tolerance %.2f pt)\n', worst, TOL_PT);
printf('%d of %d plotted dots reproduced within %.2f pt (MATLAB rng seeds 2, 8, 12, 12)\n', n_ok, n, TOL_PT);
if n_ok ~= n, exit(1); end
