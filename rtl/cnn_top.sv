
`timescale 1ns/1ps

// ============================================================
// Module : cnn_top
// Stage  : 3.8
//
// Purpose:
// - Top-level integration for 8x8 INT8 CNN accelerator.
// - Accepts 64 input pixels.
// - Runs Convolution -> ReLU -> MaxPool -> FC -> Argmax.
// - Uses one shared MAC unit for Convolution and FC.
// - Returns predicted class 0-9.
//
// Architecture:
// Input Buffer
//      |
// Convolution -- Shared MAC -- Weight ROM
//      |
// ReLU
//      |
// MaxPool
//      |
// Fully Connected -- Shared MAC -- Weight ROM
//      |
// Argmax
//      |
// class_out, done
// ============================================================

module cnn_top (

    // --------------------------------------------------------
    // 1. CLOCK AND RESET
    // --------------------------------------------------------

    input logic clk,
    input logic rst_n,

    // --------------------------------------------------------
    // 2. INPUT IMAGE INTERFACE
    // --------------------------------------------------------

    input logic start,

    input logic pixel_valid,
    output logic pixel_ready,

    input logic signed [7:0] pixel_data,
    input logic [5:0] pixel_index,

    // --------------------------------------------------------
    // 3. OUTPUT INTERFACE
    // --------------------------------------------------------

    output logic done,
    output logic [3:0] class_out

);

    // ========================================================
    // 4. TOP-LEVEL FSM
    // ========================================================

    localparam logic [2:0] STATE_IDLE =
        3'd0;

    localparam logic [2:0] STATE_LOAD_IMAGE =
        3'd1;

    localparam logic [2:0] STATE_START_PIPELINE =
        3'd2;

    localparam logic [2:0] STATE_RUN_CNN =
        3'd3;

    localparam logic [2:0] STATE_DONE =
        3'd4;

    logic [2:0] state;

    // ========================================================
    // 5. INPUT IMAGE BUFFER
    // ========================================================

    logic signed [7:0] pixel_buffer [0:63];

    logic [6:0] pixel_count;

    logic image_loaded;

    // ========================================================
    // 6. PIPELINE CONTROL
    // ========================================================

    logic conv_start;
    logic fc_start;
    logic argmax_start;

    logic conv_done;
    logic fc_done;
    logic argmax_done;

    // Once convolution finishes, the shared MAC is assigned
    // to Fully Connected for the remainder of this inference.
    logic fc_mac_select;

    // ========================================================
    // 7. CONVOLUTION SIGNALS
    // ========================================================

    logic [5:0] conv_pixel_addr;
    logic signed [7:0] conv_pixel_data;

    logic [4:0] conv_w_addr;
    logic signed [7:0] conv_w_data;

    logic [1:0] conv_b_addr;
    logic signed [31:0] conv_b_data;

    logic conv_mac_en;
    logic conv_mac_acc_load;

    logic signed [31:0] conv_mac_acc_load_data;

    logic signed [7:0] conv_mac_operand_a;
    logic signed [7:0] conv_mac_operand_b;

    logic conv_out_valid;
    logic conv_out_ready;

    logic [6:0] conv_out_index;
    logic signed [31:0] conv_out_data;

    // ========================================================
    // 8. RELU SIGNALS
    // ========================================================

    logic relu_in_valid;
    logic relu_in_ready;

    logic signed [31:0] relu_in_data;
    logic [6:0] relu_in_index;

    logic relu_out_valid;
    logic relu_out_ready;

    logic signed [7:0] relu_out_data;
    logic [6:0] relu_out_index;

    // ========================================================
    // 9. MAXPOOL SIGNALS
    // ========================================================

    logic pool_in_valid;
    logic pool_in_ready;

    logic signed [7:0] pool_in_data;
    logic [6:0] pool_in_index;

    logic pool_out_valid;
    logic pool_out_ready;

    logic signed [7:0] pool_out_data;
    logic [4:0] pool_out_index;

    // ========================================================
    // 10. FULLY CONNECTED SIGNALS
    // ========================================================

    logic fc_in_valid;
    logic fc_in_ready;

    logic signed [7:0] fc_in_data;
    logic [4:0] fc_in_index;

    logic fc_score_valid;
    logic fc_score_ready;

    logic signed [31:0] fc_score_data;
    logic [3:0] fc_score_index;

    logic [7:0] fc_w_addr;
    logic signed [7:0] fc_w_data;

    logic [3:0] fc_b_addr;
    logic signed [31:0] fc_b_data;

    logic fc_mac_acc_load;
    logic fc_mac_en;

    logic signed [31:0] fc_mac_acc_in;

    logic signed [7:0] fc_mac_operand_a;
    logic signed [7:0] fc_mac_operand_b;

    // ========================================================
    // 11. ARGMAX SIGNALS
    // ========================================================

    logic argmax_score_valid;
    logic argmax_score_ready;

    logic signed [31:0] argmax_score_data;
    logic [3:0] argmax_score_index;

    logic [3:0] argmax_class_out;

    // ========================================================
    // 12. SHARED MAC SIGNALS
    // ========================================================

    logic mac_acc_clear;
    logic mac_acc_load;
    logic mac_en;

    logic signed [31:0] mac_acc_load_data;

    logic signed [7:0] mac_operand_a;
    logic signed [7:0] mac_operand_b;

    logic signed [31:0] mac_acc_out;

    // ========================================================
    // 13. WEIGHT ROM
    // ========================================================

    weight_rom u_weight_rom (

        .conv_w_addr (conv_w_addr),
        .conv_w_data (conv_w_data),

        .conv_b_addr (conv_b_addr),
        .conv_b_data (conv_b_data),

        .fc_w_addr (fc_w_addr),
        .fc_w_data (fc_w_data),

        .fc_b_addr (fc_b_addr),
        .fc_b_data (fc_b_data)

    );

    // ========================================================
    // 14. SHARED MAC UNIT
    //
    // One MAC is shared between:
    // - Convolution
    // - Fully Connected
    //
    // fc_mac_select = 0 : Convolution owns MAC
    // fc_mac_select = 1 : Fully Connected owns MAC
    // ========================================================

    assign mac_acc_clear = 1'b0;

    assign mac_acc_load =
        fc_mac_select ?
        fc_mac_acc_load :
        conv_mac_acc_load;

    assign mac_acc_load_data =
        fc_mac_select ?
        fc_mac_acc_in :
        conv_mac_acc_load_data;

    assign mac_en =
        fc_mac_select ?
        fc_mac_en :
        conv_mac_en;

    assign mac_operand_a =
        fc_mac_select ?
        fc_mac_operand_a :
        conv_mac_operand_a;

    assign mac_operand_b =
        fc_mac_select ?
        fc_mac_operand_b :
        conv_mac_operand_b;

    mac_unit u_shared_mac (

        .clk (clk),
        .rst_n (rst_n),

        .acc_clear (mac_acc_clear),

        .acc_load (mac_acc_load),
        .acc_load_data (mac_acc_load_data),

        .mac_en (mac_en),

        .operand_a (mac_operand_a),
        .operand_b (mac_operand_b),

        .acc_out (mac_acc_out)

    );

    // ========================================================
    // 15. CONVOLUTION
    // ========================================================

    // Convolution reads the image from the internal buffer.
    assign conv_pixel_data =
        pixel_buffer[conv_pixel_addr];

    convolution u_convolution (

        .clk (clk),
        .rst_n (rst_n),

        .start (conv_start),

        .pixel_addr (conv_pixel_addr),
        .pixel_data (conv_pixel_data),

        .conv_w_addr (conv_w_addr),
        .conv_w_data (conv_w_data),

        .conv_b_addr (conv_b_addr),
        .conv_b_data (conv_b_data),

        .mac_en (conv_mac_en),

        .mac_acc_load (conv_mac_acc_load),
        .mac_acc_load_data (conv_mac_acc_load_data),

        .mac_operand_a (conv_mac_operand_a),
        .mac_operand_b (conv_mac_operand_b),

        .mac_acc_out (mac_acc_out),

        .out_valid (conv_out_valid),
        .out_ready (conv_out_ready),

        .out_index (conv_out_index),
        .out_data (conv_out_data),

        .done (conv_done)

    );

    // ========================================================
    // 16. RELU + REQUANTIZATION
    // ========================================================

    assign relu_in_valid = conv_out_valid;
    assign relu_in_data = conv_out_data;
    assign relu_in_index = conv_out_index;

    assign conv_out_ready = relu_in_ready;

    relu u_relu (

        .clk (clk),
        .rst_n (rst_n),

        .in_valid (relu_in_valid),
        .in_ready (relu_in_ready),

        .in_data (relu_in_data),
        .in_index (relu_in_index),

        .out_valid (relu_out_valid),
        .out_ready (relu_out_ready),

        .out_data (relu_out_data),
        .out_index (relu_out_index)

    );

    // ========================================================
    // 17. MAXPOOL
    // ========================================================

    assign pool_in_valid = relu_out_valid;
    assign pool_in_data = relu_out_data;
    assign pool_in_index = relu_out_index;

    assign relu_out_ready = pool_in_ready;

    max_pool u_max_pool (

        .clk (clk),
        .rst_n (rst_n),

        .in_valid (pool_in_valid),
        .in_ready (pool_in_ready),

        .in_data (pool_in_data),
        .in_index (pool_in_index),

        .out_valid (pool_out_valid),
        .out_ready (pool_out_ready),

        .out_data (pool_out_data),
        .out_index (pool_out_index)

    );

    // ========================================================
    // 18. FULLY CONNECTED
    // ========================================================

    assign fc_in_valid = pool_out_valid;
    assign fc_in_data = pool_out_data;
    assign fc_in_index = pool_out_index;

    assign pool_out_ready = fc_in_ready;

    fully_connected u_fully_connected (

        .clk (clk),
        .rst_n (rst_n),

        .start (fc_start),
        .done (fc_done),

        .in_valid (fc_in_valid),
        .in_ready (fc_in_ready),

        .in_data (fc_in_data),
        .in_index (fc_in_index),

        .score_valid (fc_score_valid),
        .score_ready (fc_score_ready),

        .score_data (fc_score_data),
        .score_index (fc_score_index),

        .fc_w_addr (fc_w_addr),
        .fc_w_data (fc_w_data),

        .fc_b_addr (fc_b_addr),
        .fc_b_data (fc_b_data),

        .mac_operand_a (fc_mac_operand_a),
        .mac_operand_b (fc_mac_operand_b),

        .mac_acc_load (fc_mac_acc_load),
        .mac_en (fc_mac_en),

        .mac_acc_in (fc_mac_acc_in),
        .mac_acc_out (mac_acc_out)

    );

    // ========================================================
    // 19. ARGMAX
    // ========================================================

    assign argmax_score_valid = fc_score_valid;
    assign argmax_score_data = fc_score_data;
    assign argmax_score_index = fc_score_index;

    assign fc_score_ready = argmax_score_ready;

    argmax u_argmax (

        .clk (clk),
        .rst_n (rst_n),

        .start (argmax_start),

        .score_valid (argmax_score_valid),
        .score_ready (argmax_score_ready),

        .score_data (argmax_score_data),
        .score_index (argmax_score_index),

        .class_out (argmax_class_out),
        .done (argmax_done)

    );

    // ========================================================
    // 20. TOP-LEVEL OUTPUTS
    // ========================================================

    assign class_out = argmax_class_out;
    assign done = (state == STATE_DONE);

    // ========================================================
    // 21. INPUT HANDSHAKE
    //
    // Accept pixels only when the top-level FSM is loading
    // an image and the received index is the expected index.
    // ========================================================

    always_comb begin

        pixel_ready = 1'b0;

        if (state == STATE_LOAD_IMAGE &&
            pixel_count < 7'd64 &&
            pixel_index == pixel_count[5:0]) begin

            pixel_ready = 1'b1;

        end

    end

    // ========================================================
    // 22. PIPELINE START CONTROL
    //
    // All three modules are started together:
    // - Convolution
    // - Fully Connected
    // - Argmax
    //
    // FC and Argmax wait for their input streams while
    // Convolution starts processing the image.
    // ========================================================

    assign conv_start =
        (state == STATE_START_PIPELINE);

    assign fc_start =
        (state == STATE_START_PIPELINE);

    assign argmax_start =
        (state == STATE_START_PIPELINE);

    // ========================================================
    // 23. TOP-LEVEL FSM
    // ========================================================

    always_ff @(posedge clk or negedge rst_n) begin

        if (!rst_n) begin

            state <= STATE_IDLE;

            pixel_count <= 7'd0;

            image_loaded <= 1'b0;

            fc_mac_select <= 1'b0;

        end

        else begin

            case (state)

                // ============================================
                // IDLE
                // ============================================

                STATE_IDLE: begin

                    image_loaded <= 1'b0;

                    fc_mac_select <= 1'b0;

                    if (start) begin

                        pixel_count <= 7'd0;

                        state <= STATE_LOAD_IMAGE;

                    end

                end

                // ============================================
                // LOAD IMAGE
                // ============================================

                STATE_LOAD_IMAGE: begin

                    if (pixel_valid && pixel_ready) begin

                        pixel_buffer[pixel_index] <= pixel_data;

                        if (pixel_count == 7'd63) begin

                            pixel_count <= 7'd64;

                            image_loaded <= 1'b1;

                            state <= STATE_START_PIPELINE;

                        end

                        else begin

                            pixel_count <= pixel_count + 1'b1;

                        end

                    end

                end

                // ============================================
                // START PIPELINE
                // ============================================

                STATE_START_PIPELINE: begin

                    // The start signals are asserted during
                    // this state and sampled by all modules
                    // at the next rising clock edge.

                    fc_mac_select <= 1'b0;

                    state <= STATE_RUN_CNN;

                end

                // ============================================
                // RUN CNN
                // ============================================

                STATE_RUN_CNN: begin

                    if (conv_done) begin
                        fc_mac_select <= 1'b1;
                    end

                    if (argmax_done) begin
                        state <= STATE_DONE;
                    end

                end

                // ============================================
                // STATE DONE
                // ============================================

                STATE_DONE: begin

                    // Tunggu start kembali LOW sebelum menerima
                    // transaksi gambar berikutnya.

                    if (!start) begin
                        state <= STATE_IDLE;
                    end

                end

                // ============================================
                // DEFAULT RECOVERY
                // ============================================

                default: begin

                    state <= STATE_IDLE;

                    pixel_count <= 7'd0;

                    image_loaded <= 1'b0;

                    fc_mac_select <= 1'b0;

                end

            endcase

        end

    end

endmodule
