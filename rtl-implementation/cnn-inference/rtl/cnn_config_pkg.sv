package cnn_config_pkg;
    localparam logic [31:0] ARCH_ID = 32'h020c0001;
    function automatic integer nch_in(input integer l);
        case(l) 0:nch_in=2; 1:nch_in=16; 2:nch_in=24; 3:nch_in=32;
            4:nch_in=48; 5:nch_in=128; default:nch_in=32; endcase
    endfunction
    function automatic integer nch_out(input integer l);
        case(l) 0:nch_out=16; 1:nch_out=24; 2:nch_out=32; 3:nch_out=48;
            4:nch_out=64; 5:nch_out=32; 6:nch_out=12; default:nch_out=1; endcase
    endfunction
    function automatic integer len_in(input integer l);
        case(l) 0:len_in=2500; 1:len_in=1250; 2:len_in=625;
            3:len_in=313; 4:len_in=157; default:len_in=1; endcase
    endfunction
    function automatic integer len_out(input integer l);
        case(l) 0:len_out=1250; 1:len_out=625; 2:len_out=313;
            3:len_out=157; 4:len_out=79; default:len_out=1; endcase
    endfunction
    // Activation tensors are stored channel-major in groups of eight. These
    // are the fixed row offsets for each layer/group; using a lookup avoids a
    // runtime channel-group * sequence-length multiplier on the BRAM address.
    function automatic integer activation_base(input integer l, input integer g);
        begin
            activation_base=0;
            case(l)
                1: if(g==1) activation_base=1250;
                2: case(g) 1:activation_base=625; 2:activation_base=1250; default:; endcase
                3: case(g) 1:activation_base=313; 2:activation_base=626; 3:activation_base=939; default:; endcase
                4: case(g) 1:activation_base=157; 2:activation_base=314; 3:activation_base=471;
                    4:activation_base=628; 5:activation_base=785; default:; endcase
                default:;
            endcase
        end
    endfunction
    function automatic integer kernel(input integer l);
        case(l) 0:kernel=9; 1:kernel=7; 2,3:kernel=5; 4:kernel=3; default:kernel=1; endcase
    endfunction
    function automatic integer weight_base(input integer l);
        case(l) 0:weight_base=0; 1:weight_base=36; 2:weight_base=372;
            3:weight_base=852; 4:weight_base=1812; 5:weight_base=2964;
            6:weight_base=3476; default:weight_base=3540; endcase
    endfunction
    function automatic integer param_base(input integer l);
        case(l) 0:param_base=0; 1:param_base=16; 2:param_base=40; 3:param_base=72;
            4:param_base=120; 5:param_base=184; 6:param_base=216; default:param_base=228; endcase
    endfunction
    function automatic logic signed [79:0] round_even(input logic signed [79:0] v, input logic [5:0] shift);
        logic [79:0] mag, q, remnant, half;
        begin
            mag = v < 0 ? $unsigned(-v) : $unsigned(v);
            q = mag;
            if(shift != 0) begin
                q = mag >> shift;
                remnant = mag & ((80'd1 << shift)-1);
                half = 80'd1 << (shift-1);
                if(remnant > half || (remnant == half && q[0])) q=q+1;
            end
            round_even = v < 0 ? -$signed(q) : $signed(q);
        end
    endfunction
    function automatic logic [31:0] crc_word(input logic [31:0] crc, input logic [31:0] data);
        logic [31:0] c;
        begin
            c=crc;
            for(integer b=0;b<4;b=b+1) begin
                c=c ^ ((data >> (b*8)) & 32'hff);
                for(integer k=0;k<8;k=k+1) c=c[0] ? (c>>1)^32'hedb88320 : c>>1;
            end
            crc_word=c;
        end
    endfunction
endpackage
