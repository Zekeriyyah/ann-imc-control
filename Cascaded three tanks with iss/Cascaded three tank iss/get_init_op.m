function [success_flag, init_ss] = get_init_op()
    % Returns steady-state operating points for a 3-tank system
    % Format: [u1_ss, u2_ss, u3_ss, y1_ss, y2_ss, y3_ss]
    %   u1_ss: Pump inflow (e.g., mL/s)
    %   u2_ss: Valve setting between Tank1-Tank2 (0-1)
    %   u3_ss: Valve setting between Tank2-Tank3 (0-1)
    %   y1_ss: Tank1 liquid level (cm)
    %   y2_ss: Tank2 liquid level (cm)
    %   y3_ss: Tank3 liquid level (cm)

    % --- Steady-State Values (Replace with Actual System Values) ---
    % Typical values for a lab-scale system (adjust based on your setup)
    init_ss = [100, 0.4, 0.2, 14.29, 13.51, 16.06]; 
    
    % --- Validation Checks ---
    % 1. Check valve settings are in [0,1]
    if any(init_ss(2:3) < 0) || any(init_ss(2:3) > 1)
        warning('Valve settings (u2/u3) outside [0,1] range. Check values.');
        success_flag = false;
        return;
    end
    
    % 2. Check tank levels are positive
    if any(init_ss(4:6) < 0)
        warning('Negative tank levels detected. Check measurements.');
        success_flag = false;
        return;
    end
    
    success_flag = true;
end