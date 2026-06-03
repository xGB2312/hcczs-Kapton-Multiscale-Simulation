*keyword
*title
Fake Kapton Impact Model
*part
$ pid secid mid eosid hgid grav adpopt tmid
1, 10, 1001, 0, 0, 0, 0, 0
Kapton film
*section_shell
10, 2, 0.05
*mat_piecewise_linear_plasticity
$ mid ro e pr sigy etan fail
1001, 1.42e-9, 2500.0, 0.34, 70.0, 25.0, 0.12
*node
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
*element_shell
1, 1, 1, 2, 3, 4
*contact_automatic_surface_to_surface
$ simplified contact block
*boundary_spc_set
$ simplified boundary block
*initial_velocity
$ simplified initial velocity block
*database_binary_d3plot
1.0
*database_glstat
1.0
*database_matsum
1.0
*database_nodout
1.0
*control_timestep
0, 0.67
*end
