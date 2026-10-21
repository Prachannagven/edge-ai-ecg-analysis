"""Independent cocotb transport smoke test; full-speed arithmetic is in regression.cpp."""
import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge,RisingEdge,ReadOnly

@cocotb.test()
async def axil_reset_and_skew(d):
    cocotb.start_soon(Clock(d.aclk,10,unit='ns').start())
    for name in ['s_axi_awvalid','s_axi_wvalid','s_axi_bready','s_axi_arvalid','s_axi_rready',
                 's_axis_tvalid','m_axis_tready','s_axi_awaddr','s_axi_wdata','s_axi_araddr',
                 's_axi_awprot','s_axi_arprot','s_axis_tdata','s_axis_tkeep','s_axis_tlast']:
        getattr(d,name).value=0
    d.s_axi_wstrb.value=15;d.aresetn.value=0
    for _ in range(5):await RisingEdge(d.aclk)
    await FallingEdge(d.aclk);d.aresetn.value=1

    async def write(addr,value,skew=0,response=0):
        async def channel(prefix,value_name,value,delay):
            for _ in range(delay):await FallingEdge(d.aclk)
            await FallingEdge(d.aclk)
            getattr(d,value_name).value=value;getattr(d,prefix+'valid').value=1
            for _ in range(100):
                await RisingEdge(d.aclk)
                if int(getattr(d,prefix+'ready').value):break
            else:raise AssertionError('AXI write timeout')
            await FallingEdge(d.aclk);getattr(d,prefix+'valid').value=0
        aw=cocotb.start_soon(channel('s_axi_aw','s_axi_awaddr',addr,max(0,-skew)))
        w=cocotb.start_soon(channel('s_axi_w','s_axi_wdata',value,max(0,skew)))
        await aw;await w
        for _ in range(100):
            await RisingEdge(d.aclk);await ReadOnly()
            if int(d.s_axi_bvalid.value):break
        else:raise AssertionError('AXI response timeout')
        assert int(d.s_axi_bresp.value)==response
        await FallingEdge(d.aclk);d.s_axi_bready.value=1
        await FallingEdge(d.aclk);d.s_axi_bready.value=0

    async def read(addr):
        await FallingEdge(d.aclk);d.s_axi_araddr.value=addr;d.s_axi_arvalid.value=1
        while True:
            await RisingEdge(d.aclk)
            if int(d.s_axi_arready.value):break
        await FallingEdge(d.aclk);d.s_axi_arvalid.value=0
        while True:
            await RisingEdge(d.aclk);await ReadOnly()
            if int(d.s_axi_rvalid.value):break
        assert int(d.s_axi_rresp.value)==0
        value=int(d.s_axi_rdata.value)
        await FallingEdge(d.aclk);d.s_axi_rready.value=1
        await FallingEdge(d.aclk);d.s_axi_rready.value=0
        return value

    assert await read(8)==0x10000
    rng=random.Random(17)
    for _ in range(32):
        value=rng.getrandbits(32)
        await write(0x20,value,rng.randrange(-4,5))
        assert await read(0x20)==value
    await write(0,1,response=2)  # cannot start an unloaded model
    assert await read(0x1c)
    await write(0,2);await write(0x10004,1,response=2) # load must be sequential
    await write(0x1c,0xffffffff)
    assert await read(0x1c)==0
