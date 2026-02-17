% After training your model
max_in = 1.0; % Because your data is normalized to [-1, 1]
num_tests = 50;
is_bibs_stable = empirical_bibs_test(inv_net, max_in, num_tests);