use super::*;

use std::sync::{Arc, Mutex};

use dam::simulation::ProgramBuilder;
use dam::structures::Time;
use dam::utility_contexts::{FunctionContext, GeneratorContext};
use ndarray::Array2;

use crate::primitives::elem::StopType;
use crate::utils::events::SimpleEvent;

fn framed<T>(value: T, stop: Option<StopType>) -> Elem<T> {
    match stop {
        Some(level) => Elem::ValStop(value, level),
        None => Elem::Val(value),
    }
}

fn check_acknowledgments(ack_based_on_waddr: bool) {
    let mut builder = ProgramBuilder::default();
    let (address_snd, address_rcv) = builder.unbounded();
    let (data_snd, data_rcv) = builder.unbounded();
    let (ack_snd, ack_rcv) = builder.unbounded();
    let (request_snd, request_rcv) = builder.unbounded::<ParAddrs>();
    let (response_snd, response_rcv) = builder.unbounded();
    // Exercise all four combinations of Val and ValStop on the two inputs.
    let address_stops = [None, None, Some(1), None, None, Some(2)];
    let data_stops = [None, Some(1), None, Some(1), None, Some(3)];
    builder.add_child(GeneratorContext::new(
        move || {
            address_stops.into_iter().enumerate().map(|(index, stop)| {
                framed(
                    Tile::new(
                        Array2::from_elem((1, 1), index as u64).into_shared(),
                        8,
                        false,
                    ),
                    stop,
                )
            })
        },
        address_snd,
    ));
    builder.add_child(GeneratorContext::new(
        move || {
            data_stops
                .into_iter()
                .map(|stop| framed(Tile::<f32>::new_blank(vec![2, 2], 4, false), stop))
        },
        data_snd,
    ));
    builder.add_child(RandomOffChipStore::<SimpleEvent, f32>::new(
        vec![2, 3],
        String::new(), // No backing file; exercise timing-only writes.
        2,
        2,
        4,
        0,
        4,
        2,
        request_snd,
        response_rcv,
        address_rcv,
        data_rcv,
        Some(ack_snd),
        0,
        ack_based_on_waddr,
    ));

    // Each tile takes four responses across two batches, with staggered delays.
    let responses = Arc::new(Mutex::new(Vec::new()));
    let recorded_responses = responses.clone();
    let mut memory = FunctionContext::new();
    request_rcv.attach_receiver(&memory);
    response_snd.attach_sender(&memory);
    memory.set_run(move |time| {
        while let Ok(request) = request_rcv.dequeue(time) {
            for (index, address) in request.data.addrs.into_iter().enumerate() {
                let ready = request.time + 10 + index as u64;
                recorded_responses.lock().unwrap().push(ready.time());
                response_snd
                    .enqueue(
                        time,
                        ChannelElement {
                            time: ready,
                            data: address,
                        },
                    )
                    .unwrap();
            }
        }
    });
    builder.add_child(memory);

    let outputs = Arc::new(Mutex::new(Vec::new()));
    let recorded_outputs = outputs.clone();
    let mut sink = FunctionContext::new();
    ack_rcv.attach_receiver(&sink);
    sink.set_run(move |time| {
        while let Ok(output) = ack_rcv.dequeue(time) {
            recorded_outputs
                .lock()
                .unwrap()
                .push((output.time.time(), output.data));
        }
    });
    builder.add_child(sink);
    builder
        .initialize(Default::default())
        .unwrap()
        .run(Default::default());

    let responses = responses.lock().unwrap();
    let outputs = outputs.lock().unwrap();
    assert_eq!(responses.len(), 24);
    assert_eq!(outputs.len(), 6);
    let expected_stops = if ack_based_on_waddr {
        address_stops
    } else {
        data_stops
    };
    for (index, ((output_time, output), expected_stop)) in
        outputs.iter().zip(expected_stops).enumerate()
    {
        let (tile, stop) = match output {
            Elem::Val(tile) => (tile, None),
            Elem::ValStop(tile, level) => (tile, Some(*level)),
        };
        assert_eq!(tile.shape, [1, 1]);
        assert_eq!(tile.bytes_per_elem, 8);
        assert!(!tile.read_from_mu);
        assert_eq!(tile.underlying.as_ref().unwrap()[[0, 0]], 0);
        assert_eq!(stop, expected_stop);
        let last_response = responses[index * 4..(index + 1) * 4].iter().max().unwrap();
        assert!(
            output_time >= last_response,
            "acknowledgment preceded write completion"
        );
    }
}

#[test]
fn zero_acknowledgments_wait_for_writes_and_follow_address_stops() {
    check_acknowledgments(true);
}

#[test]
fn zero_acknowledgments_wait_for_writes_and_follow_data_stops() {
    check_acknowledgments(false);
}
