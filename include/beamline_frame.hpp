#pragma once
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace carbon {
// Free-flight only outside the CT box; a miss stays outside and is escaped by transport.
inline void advance_to_ct_box(float& x,float& y,float& z,float dx,float dy,float dz,
                             float x0,float x1,float y0,float y1,float z0,float z1) {
    const float p[]{x,y,z},d[]{dx,dy,dz},lo[]{x0,y0,z0},hi[]{x1,y1,z1};
    float enter=0,exit=1.e30F;
    for(int i=0;i<3;++i) {
        if(std::abs(d[i])<1.e-8F){if(p[i]<lo[i]||p[i]>=hi[i])return;continue;}
        float a=(lo[i]-p[i])/d[i],b=(hi[i]-p[i])/d[i];
        if(a>b){float t=a;a=b;b=t;}
        if(a>enter)enter=a;
        if(b<exit)exit=b;
    }
    if(exit<enter || enter==0)return;
    enter+=1.e-4F;x+=enter*dx;y+=enter*dy;z+=enter*dz;
}
// Proper rigid transform: canonical Cu/air -> fixed patient coordinates.
// Local z=0 is a plane before tissue; centre_z is the Cu centre in this frame.
struct BeamlineFrame {
    bool enabled{false};
    float origin[3]{};
    float axis[3][3]{{1,0,0},{0,1,0},{0,0,1}};
    float centre_z{};
    void vector_to_local(float& x,float& y,float& z) const {
        const float a=x,b=y,c=z;
        x=axis[0][0]*a+axis[0][1]*b+axis[0][2]*c;
        y=axis[1][0]*a+axis[1][1]*b+axis[1][2]*c;
        z=axis[2][0]*a+axis[2][1]*b+axis[2][2]*c;
    }
    void vector_to_patient(float& x,float& y,float& z) const {
        const float a=x,b=y,c=z;
        x=axis[0][0]*a+axis[1][0]*b+axis[2][0]*c;
        y=axis[0][1]*a+axis[1][1]*b+axis[2][1]*c;
        z=axis[0][2]*a+axis[1][2]*b+axis[2][2]*c;
    }
    void to_local(float& x,float& y,float& z,float& dx,float& dy,float& dz) const {
        if(!enabled)return;
        x-=origin[0];y-=origin[1];z-=origin[2];
        vector_to_local(x,y,z);vector_to_local(dx,dy,dz);
    }
    void to_patient(float& x,float& y,float& z,float& dx,float& dy,float& dz) const {
        if(!enabled)return;
        vector_to_patient(x,y,z);x+=origin[0];y+=origin[1];z+=origin[2];
        vector_to_patient(dx,dy,dz);
    }
    static BeamlineFrame load(const std::filesystem::path& path) {
        BeamlineFrame f; std::ifstream in(path);std::string magic;
        if(!(in>>magic)||magic!="MAIGO_BEAM_FRAME_V1")
            throw std::runtime_error("Invalid beamline frame: "+path.string());
        for(auto& v:f.origin)in>>v;
        for(auto& a:f.axis)for(auto& v:a)in>>v;
        in>>f.centre_z;
        if(!in||!std::isfinite(f.centre_z))throw std::runtime_error("Incomplete beamline frame");
        std::string extra;if(in>>extra)throw std::runtime_error("Extra beamline frame fields");
        for(auto v:f.origin)if(!std::isfinite(v))throw std::runtime_error("Invalid frame origin");
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            float dot=0;for(int k=0;k<3;++k)dot+=f.axis[i][k]*f.axis[j][k];
            if(!std::isfinite(dot)||std::abs(dot-(i==j?1.F:0.F))>1.e-5F)
                throw std::runtime_error("Beamline axes must be orthonormal");
        }
        const auto& a=f.axis;
        const float det=a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
                       -a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
                       +a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
        if(det<0.99999F)throw std::runtime_error("Beamline frame must preserve handedness");
        f.enabled=true;return f;
    }
};
}
