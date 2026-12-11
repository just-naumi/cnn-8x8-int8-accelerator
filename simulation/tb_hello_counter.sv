`timescale 1ns/1ps

module tb_hello_counter;

    logic       clk;
    logic       rst_n;
    logic [3:0] count;

    hello_counter dut (
        .clk   (clk),
        .rst_n (rst_n),
        .count (count)
    );

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    initial begin
        $dumpfile("hello_counter.vcd");
        $dumpvars(0, tb_hello_counter);

        rst_n = 0;
        #20;
        rst_n = 1;
        #100;
        $finish;
    end

endmodule
