#include "Vnumeric_unit.h"
#include <cstdint>
#include <iostream>
#include <random>
#include <limits>
int main(){
 Vnumeric_unit d;std::mt19937_64 rng(17);
 for(int i=0;i<100000;i++){
  int64_t acc=int64_t(rng()&((1ull<<47)-1))-(1ll<<46);
  int32_t mult=int32_t((rng()&0x7fffffff)|1);unsigned shift=i%64;bool relu=(i/64)&1;
  if(i<1024){acc=int64_t(i/2)-256;mult=1;shift=1;} // signed half-way values
  __int128 product=__int128(acc)*mult,mag=product<0?-product:product,q=mag;
  if(shift){q=mag>>shift;auto r=mag- (q<<shift),half=__int128(1)<<(shift-1);if(r>half||(r==half&&(q&1)))q++;}
  if(product<0)q=-q;
  int64_t lo=relu?0:std::numeric_limits<int32_t>::min(),hi=relu?32767:std::numeric_limits<int32_t>::max();
  int32_t expected=q<lo?int32_t(lo):q>hi?int32_t(hi):int32_t(q);
  d.acc=uint64_t(acc)&((1ull<<48)-1);d.multiplier=uint32_t(mult);d.shift=shift;d.relu=relu;d.eval();
  if(int32_t(d.result)!=expected){std::cerr<<"FAIL arithmetic case "<<i<<"\n";return 1;}
 }
 std::cout<<"PASS 100000 signed ACC48 x multiplier31 / ties-even / saturation cases\n";
}
