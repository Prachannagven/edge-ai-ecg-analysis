`timescale 1ns/1ps

module tb_qrs_heart_rate;
    localparam int SAMPLE_RATE_HZ = 100;
    localparam int BEAT_PERIOD_SAMPLES = 60; // 100 BPM
    localparam int BEAT_COUNT = 9;

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic sample_valid = 1'b0;
    logic signed [15:0] sample_in = '0;
    logic qrs_valid;
    logic [31:0] qrs_sample_interval;
    logic heart_rate_valid;
    logic [15:0] heart_rate_bpm;

    int accepted_qrs = 0;
    int hr_updates = 0;
    int sample_number = 0;
    int last_interval = 0;
    int last_bpm = 0;

    always #5 clk = ~clk;

    qrs_heart_rate #(
        .SAMPLE_RATE_HZ(SAMPLE_RATE_HZ),
        .INTEGRATION_MS(150),
        .REFRACTORY_MS(200),
        .MIN_RR_MS(300),
        .MAX_RR_MS(2000)
    ) dut (
        .clk(clk),
        .rst(rst),
        .sample_valid(sample_valid),
        .sample_in(sample_in),
        .qrs_valid(qrs_valid),
        .qrs_sample_interval(qrs_sample_interval),
        .heart_rate_valid(heart_rate_valid),
        .heart_rate_bpm(heart_rate_bpm)
    );

    task automatic drive_sample(input logic signed [15:0] value);
        @(negedge clk);
        sample_valid = 1'b1;
        sample_in = value;
        @(posedge clk);
        #1;
        sample_number++;
        if (qrs_valid) begin
            accepted_qrs++;
            last_interval = qrs_sample_interval;
            $display("QRS %0d at input sample %0d, interval=%0d",
                     accepted_qrs, sample_number, qrs_sample_interval);
        end
        if (heart_rate_valid) begin
            hr_updates++;
            last_bpm = heart_rate_bpm;
            $display("HR update %0d: %0d BPM", hr_updates, heart_rate_bpm);
        end
    endtask

    function automatic logic signed [15:0] ecg_sample(input int phase);
        case (phase)
            0: ecg_sample = 16'sd0;
            1: ecg_sample = 16'sd120;
            2: ecg_sample = 16'sd600;
            3: ecg_sample = 16'sd1500;
            4: ecg_sample = 16'sd700;
            5: ecg_sample = -16'sd180;
            6: ecg_sample = 16'sd0;
            default: ecg_sample = 16'sd0;
        endcase
    endfunction

    int beat_index;
    int phase;
    initial begin
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // Initial quiet period lets the moving window fill before the first
        // synthetic QRS. Every beat is 60 samples apart at 100 Hz.
        repeat (40) drive_sample(16'sd0);
        for (beat_index = 0; beat_index < BEAT_COUNT; beat_index++) begin
            for (phase = 0; phase < BEAT_PERIOD_SAMPLES; phase++) begin
                if (phase < 7)
                    drive_sample(ecg_sample(phase));
                else
                    drive_sample(16'sd0);
            end
        end
        repeat (200) drive_sample(16'sd0);

        @(negedge clk);
        sample_valid = 1'b0;
        if (accepted_qrs != BEAT_COUNT) begin
            $fatal(1, "Expected %0d QRS events, got %0d", BEAT_COUNT, accepted_qrs);
        end
        if (hr_updates != BEAT_COUNT - 1) begin
            $fatal(1, "Expected %0d HR updates, got %0d", BEAT_COUNT - 1, hr_updates);
        end
        if ((last_interval < BEAT_PERIOD_SAMPLES - 1) ||
            (last_interval > BEAT_PERIOD_SAMPLES + 1)) begin
            $fatal(1, "Expected RR interval within 1 sample of %0d, got %0d",
                   BEAT_PERIOD_SAMPLES, last_interval);
        end
        if ((last_bpm < 98) || (last_bpm > 102)) begin
            $fatal(1, "Expected BPM within 2 of 100, got %0d", last_bpm);
        end

        $display("PASS: %0d QRS events, RR=%0d samples (expected %0d), HR=%0d BPM (expected 100)",
                 accepted_qrs, last_interval, BEAT_PERIOD_SAMPLES, last_bpm);
        $finish;
    end

    initial begin
        #2000000;
        $fatal(1, "Simulation timeout");
    end
endmodule
